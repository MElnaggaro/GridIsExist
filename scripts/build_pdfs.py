"""Build publication-quality PDFs for the final report and 16:9 presentation slides.

Generates:
* ``report/AIE322_Report.pdf``       (from ``report/AIE322_Report.md``)
* ``docs/presentation_slides.pdf``   (16:9 widescreen slide deck matching Issue #7)
* ``presentation/presentation_slides.pdf`` (convenience mirror)

Uses Python ``markdown`` + KaTeX + Mermaid rendered to vector PDF through headless
Microsoft Edge or Google Chrome.
"""

from __future__ import annotations

import html
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple

import markdown

ROOT = Path(__file__).resolve().parents[1]


def find_browser() -> Path:
    candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ]
    for c in candidates:
        p = Path(c)
        if p.exists():
            return p
    for name in ("msedge", "chrome", "chromium", "google-chrome"):
        found = shutil.which(name)
        if found:
            return Path(found)
    raise RuntimeError("Neither Microsoft Edge nor Google Chrome was found for headless PDF printing.")


def print_html_to_pdf(html_content: str, pdf_path: Path, base_dir: Path) -> Path:
    browser = find_browser()
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".html", dir=str(base_dir), delete=False, encoding="utf-8"
    ) as tmp:
        tmp.write(html_content)
        tmp_path = Path(tmp.name)

    try:
        cmd = [
            str(browser),
            "--headless",
            "--disable-gpu",
            "--allow-file-access-from-files",
            "--virtual-time-budget=12000",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_path.resolve()}",
            tmp_path.resolve().as_uri(),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if proc.returncode != 0 or not pdf_path.exists():
            raise RuntimeError(f"Browser PDF export failed ({proc.returncode}): {proc.stderr}")
    finally:
        tmp_path.unlink(missing_ok=True)
    return pdf_path


def markdown_to_rich_html_body(md_text: str) -> str:
    """Convert Markdown while protecting Mermaid blocks and LaTeX math from underscore mangling."""
    placeholders: List[Tuple[str, str]] = []

    def stash(replacement_html: str) -> str:
        token = f"@@STASHTOKEN{len(placeholders)}@@"
        placeholders.append((token, replacement_html))
        return token

    # 1. Extract ```mermaid ... ``` fenced blocks
    def repl_mermaid(match: re.Match[str]) -> str:
        code = html.escape(match.group(1).strip())
        return stash(f'<div class="mermaid-wrap"><pre class="mermaid">{code}</pre></div>')

    md_text = re.sub(r"```mermaid\s*\n(.*?)```", repl_mermaid, md_text, flags=re.DOTALL)

    # 2. Protect fenced code blocks temporarily so $ inside code is untouched
    code_blocks: List[Tuple[str, str]] = []

    def repl_code(match: re.Match[str]) -> str:
        tok = f"@@CODEBLOCK{len(code_blocks)}@@"
        code_blocks.append((tok, match.group(0)))
        return tok

    md_text = re.sub(r"```.*?```", repl_code, md_text, flags=re.DOTALL)
    md_text = re.sub(r"`[^`\n]+`", repl_code, md_text)

    # 3. Protect display math $$...$$ and inline math $...$
    def repl_display_math(match: re.Match[str]) -> str:
        tex = html.escape(match.group(1).strip())
        return stash(f'<div class="math-display">$${tex}$$</div>')

    def repl_inline_math(match: re.Match[str]) -> str:
        tex = html.escape(match.group(1))
        return stash(f'<span class="math-inline">${tex}$</span>')

    md_text = re.sub(r"\$\$(.*?)\$\$", repl_display_math, md_text, flags=re.DOTALL)
    md_text = re.sub(r"(?<!\$)\$(?!\$)([^\$\n]+?)(?<!\$)\$(?!\$)", repl_inline_math, md_text)

    # Restore code spans before markdown conversion
    for tok, original in code_blocks:
        md_text = md_text.replace(tok, original)

    body = markdown.markdown(md_text, extensions=["tables", "fenced_code", "sane_lists"])

    for token, replacement_html in placeholders:
        body = body.replace(f"<p>{token}</p>", replacement_html)
        body = body.replace(token, replacement_html)
    return body


REPORT_CSS = """
@page {
    size: A4;
    margin: 15mm 15mm 16mm 15mm;
}
* { box-sizing: border-box; }
body {
    font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, Roboto, Arial, sans-serif;
    font-size: 9.8pt;
    line-height: 1.52;
    color: #1e293b;
    margin: 0;
    padding: 0;
}
h1 {
    font-size: 16.5pt;
    line-height: 1.28;
    color: #0f172a;
    border-bottom: 2.5px solid #2563eb;
    padding-bottom: 8px;
    margin-top: 0;
    margin-bottom: 10px;
}
h2 {
    font-size: 13pt;
    color: #1e3a8a;
    border-bottom: 1px solid #cbd5e1;
    padding-bottom: 4px;
    margin-top: 18px;
    margin-bottom: 8px;
    page-break-after: avoid;
}
h3 {
    font-size: 11pt;
    color: #0f172a;
    margin-top: 13px;
    margin-bottom: 5px;
    page-break-after: avoid;
}
h4 {
    font-size: 10pt;
    color: #334155;
    margin-top: 10px;
    margin-bottom: 4px;
    page-break-after: avoid;
}
p, li {
    text-align: justify;
    margin-top: 4px;
    margin-bottom: 6px;
}
ul, ol {
    padding-left: 20px;
    margin-top: 4px;
    margin-bottom: 8px;
}
hr {
    border: none;
    border-top: 1px solid #e2e8f0;
    margin: 14px 0;
}
table {
    width: 100%;
    border-collapse: collapse;
    margin: 10px 0 12px 0;
    font-size: 8.6pt;
    page-break-inside: avoid;
}
th {
    background: #0f172a;
    color: #f8fafc;
    font-weight: 600;
    text-align: left;
    padding: 6px 8px;
    border: 1px solid #1e293b;
}
td {
    padding: 5px 8px;
    border: 1px solid #cbd5e1;
    vertical-align: top;
}
tr:nth-child(even) td {
    background: #f8fafc;
}
code {
    font-family: 'Cascadia Mono', Consolas, 'Courier New', monospace;
    font-size: 8.5pt;
    background: #f1f5f9;
    color: #0f172a;
    padding: 1px 4px;
    border-radius: 3px;
}
pre {
    background: #0f172a;
    color: #e2e8f0;
    padding: 9px 12px;
    border-radius: 6px;
    white-space: pre-wrap;
    word-break: break-word;
    overflow: hidden;
    font-size: 8.1pt;
    line-height: 1.4;
    page-break-inside: avoid;
    margin: 8px 0;
}
pre code {
    background: transparent;
    color: inherit;
    padding: 0;
}
img {
    display: block;
    max-width: 94%;
    max-height: 118mm;
    width: auto;
    height: auto;
    margin: 10px auto 4px auto;
    border: 1px solid #e2e8f0;
    border-radius: 6px;
    page-break-inside: avoid;
}
img + em, p > em:only-child {
    display: block;
    text-align: center;
    font-size: 8.5pt;
    color: #475569;
    margin-bottom: 10px;
}
.math-display {
    margin: 8px 0;
    text-align: center;
    page-break-inside: avoid;
}
.mermaid-wrap {
    text-align: center;
    margin: 10px 0;
    page-break-inside: avoid;
}
pre.mermaid {
    background: #ffffff;
    color: #0f172a;
    border: 1px solid #e2e8f0;
    display: inline-block;
    padding: 8px 14px;
}
"""


def build_report_pdf() -> Path:
    md_path = ROOT / "report" / "AIE322_Report.md"
    pdf_path = ROOT / "report" / "AIE322_Report.pdf"
    body = markdown_to_rich_html_body(md_path.read_text(encoding="utf-8"))
    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>AIE322 Final Report — GridIsExist</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
<style>{REPORT_CSS}</style>
</head>
<body>
{body}
<script src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.min.js"></script>
<script>
document.addEventListener("DOMContentLoaded", function() {{
  if (window.renderMathInElement) {{
    renderMathInElement(document.body, {{
      delimiters: [
        {{left: "$$", right: "$$", display: true}},
        {{left: "$", right: "$", display: false}}
      ],
      throwOnError: false
    }});
  }}
  if (window.mermaid) {{
    mermaid.initialize({{ startOnLoad: true, theme: "neutral", securityLevel: "loose" }});
  }}
}});
</script>
</body>
</html>
"""
    return print_html_to_pdf(html_doc, pdf_path, base_dir=md_path.parent)


def build_presentation_pdf() -> Path:
    fig = (ROOT / "results" / "figures").resolve().as_uri()
    slides_html = rf"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>GridIsExist — AIE322 Presentation Slides</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
<style>
@page {{
    size: 13.333in 7.5in;
    margin: 0;
}}
* {{ box-sizing: border-box; }}
html, body {{
    margin: 0;
    padding: 0;
    background: #0b1120;
    font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, Roboto, Arial, sans-serif;
    color: #f1f5f9;
    -webkit-print-color-adjust: exact;
    print-color-adjust: exact;
}}
.slide {{
    width: 13.333in;
    height: 7.5in;
    padding: 0.48in 0.62in 0.42in 0.62in;
    background: linear-gradient(145deg, #0d1323 0%, #111a2e 65%, #0f172a 100%);
    position: relative;
    page-break-after: always;
    overflow: hidden;
    display: flex;
    flex-direction: column;
}}
.slide:last-child {{ page-break-after: auto; }}
.topbar {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 1.5px solid #263554;
    padding-bottom: 10px;
    margin-bottom: 18px;
}}
.kicker {{
    font-size: 11pt;
    font-weight: 700;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    color: #38bdf8;
}}
.slide-num {{
    font-size: 10.5pt;
    color: #94a3b8;
    font-family: 'Cascadia Mono', Consolas, monospace;
}}
h1 {{
    font-size: 32pt;
    line-height: 1.18;
    margin: 0 0 14px 0;
    color: #ffffff;
}}
h2 {{
    font-size: 22pt;
    margin: 0 0 12px 0;
    color: #f8fafc;
}}
h3 {{
    font-size: 14pt;
    margin: 0 0 8px 0;
    color: #38bdf8;
}}
p, li {{
    font-size: 12.2pt;
    line-height: 1.48;
    color: #cbd5e1;
    margin: 4px 0;
}}
ul {{ padding-left: 20px; margin: 6px 0; }}
.grid-2 {{
    display: grid;
    grid-template-columns: 1.05fr 0.95fr;
    gap: 22px;
    flex: 1;
    align-items: stretch;
}}
.grid-3 {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 16px;
    flex: 1;
}}
.card {{
    background: rgba(22, 31, 50, 0.92);
    border: 1px solid #2b3c5e;
    border-radius: 12px;
    padding: 16px 18px;
}}
.card-emerald {{ border-top: 4px solid #10b981; }}
.card-cyan {{ border-top: 4px solid #38bdf8; }}
.card-rose {{ border-top: 4px solid #f43f5e; }}
.card-indigo {{ border-top: 4px solid #6366f1; }}
.pill {{
    display: inline-block;
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 10pt;
    font-weight: 700;
    background: #1e293b;
    color: #38bdf8;
    border: 1px solid #334155;
    margin-right: 8px;
}}
.fig-box {{
    background: #ffffff;
    border-radius: 10px;
    padding: 8px;
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
}}
.fig-dark {{
    background: #0b1120;
    border: 1px solid #334155;
}}
.fig-box img {{
    max-width: 100%;
    max-height: 4.95in;
    object-fit: contain;
}}
table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 10.6pt;
    margin-top: 6px;
}}
th {{
    background: #1e293b;
    color: #38bdf8;
    text-align: left;
    padding: 8px 10px;
    border-bottom: 2px solid #38bdf8;
}}
td {{
    padding: 7px 10px;
    border-bottom: 1px solid #263554;
    color: #e2e8f0;
}}
code {{
    font-family: 'Cascadia Mono', Consolas, monospace;
    background: #1e293b;
    color: #7dd3fc;
    padding: 2px 6px;
    border-radius: 4px;
    font-size: 10.5pt;
}}
.kpi-row {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 14px;
    margin-bottom: 14px;
}}
.kpi {{
    background: #162036;
    border: 1px solid #2b3c5e;
    border-radius: 10px;
    padding: 10px 14px;
}}
.kpi .val {{
    font-size: 20pt;
    font-weight: 800;
    color: #10b981;
}}
.kpi .lbl {{
    font-size: 9.8pt;
    color: #94a3b8;
}}
.eq {{
    background: #0d1526;
    border-left: 3px solid #6366f1;
    padding: 8px 14px;
    border-radius: 6px;
    margin: 8px 0;
    font-size: 11.5pt;
}}
</style>
</head>
<body>

<!-- SLIDE 1: TITLE -->
<section class="slide" style="justify-content: center;">
  <div style="margin-bottom: 18px;">
    <span class="pill">Alamein International University</span>
    <span class="pill">Faculty of Computer Science &amp; Engineering</span>
    <span class="pill">AIE322 — Advanced Machine Learning</span>
  </div>
  <h1>GridIsExist: Custom 6×6 Gridworld &amp;<br>From-Scratch Reinforcement Learning</h1>
  <p style="font-size: 15.5pt; color: #94a3b8; max-width: 10.5in; margin-bottom: 26px;">
    Rigorous MDP Formulation, Implementation, Multi-Seed Evaluation, Unfamiliar Variant Robustness,
    and Native Pygame Studio across <b>Value Iteration</b>, <b>Tabular Q-Learning</b>, and <b>PyTorch REINFORCE</b>.
  </p>
  <div class="kpi-row" style="max-width: 11.2in;">
    <div class="kpi"><div class="val" style="color:#38bdf8;">144 States</div><div class="lbl">6×6 Grid × 4 Collectible Masks</div></div>
    <div class="kpi"><div class="val">3 Paradigms</div><div class="lbl">DP • Tabular TD • Policy Gradient</div></div>
    <div class="kpi"><div class="val" style="color:#f59e0b;">71 / 71</div><div class="lbl">Automated Pytest Unit &amp; GUI Tests</div></div>
    <div class="kpi"><div class="val" style="color:#a78bfa;">6,000 Eps</div><div class="lbl">Frozen §6 Bonus Robustness Eval</div></div>
  </div>
  <div class="card" style="max-width: 11.2in; padding: 14px 20px;">
    <p style="font-size: 11.8pt; margin:0; color:#e2e8f0;">
      <b>Project Team:</b> &nbsp;
      <b>Mohammed Ayman</b> (<code>23101455</code>) — MDP Env, Value Iteration, §6 Bonus Robustness, Pygame Studio &amp; Integration
      &nbsp;&nbsp;|&nbsp;&nbsp;
      <b>Jana Hegazy</b> (<code>23101377</code>) — Tabular Q-Learning, PyTorch REINFORCE, 5-Seed Evaluation &amp; 300-DPI Visualization
    </p>
  </div>
</section>

<!-- SLIDE 2: OBJECTIVES & PROBLEM -->
<section class="slide">
  <div class="topbar"><span class="kicker">1 • Project Problem &amp; Objectives</span><span class="slide-num">02 / 13</span></div>
  <h2>Comparing Three Fundamental RL Paradigms on One Shared Game</h2>
  <div class="grid-3" style="margin-top: 8px;">
    <div class="card card-emerald">
      <h3>Model-Based Planning (DP)</h3>
      <p><b>Synchronous Value Iteration</b> (NumPy)</p>
      <ul>
        <li>Uses explicit transition model <code>P[s][a]</code>.</li>
        <li>Sweeps all 144 states to compute exact $V^*(s)$, $Q^*(s,a)$, and $\pi^*(s)$.</li>
        <li>Establishes the exact mathematical upper bound on performance.</li>
      </ul>
    </div>
    <div class="card card-cyan">
      <h3>Model-Free Value-Based (TD)</h3>
      <p><b>Tabular Q-Learning</b> (NumPy)</p>
      <ul>
        <li>Learns strictly from <code>reset()</code> &amp; <code>step()</code>; zero access to <code>env.P</code>.</li>
        <li>Bootstraps off-policy TD(0) targets after every transition.</li>
        <li>Balances exploration via decaying $\varepsilon$-greedy with uniform tie-breaking.</li>
      </ul>
    </div>
    <div class="card card-rose">
      <h3>Model-Free Policy-Based (PG)</h3>
      <p><b>Monte Carlo REINFORCE</b> (PyTorch)</p>
      <ul>
        <li>Parameterizes $\pi_\theta(a \mid s)$ directly via a <code>14→64→64→4</code> MLP.</li>
        <li>Optimizes episodic discounted returns $G_t$ via policy gradient theorem.</li>
        <li>Includes scale-only return normalization &amp; gradient norm clipping.</li>
      </ul>
    </div>
  </div>
  <div class="card" style="margin-top: 16px;">
    <h3>End-to-End Engineering Goals</h3>
    <p>1) Shared canonical 6×6 environment &amp; reward contract &nbsp;•&nbsp; 2) Disjoint 5-seed training vs. 100-episode held-out evaluation &nbsp;•&nbsp; 3) Official §6 Bonus robustness across 3 single-factor unseen variants (strictly frozen) &nbsp;•&nbsp; 4) Native <b>Pygame RL Studio</b>.</p>
  </div>
</section>

<!-- SLIDE 3: GAME & PYGAME STUDIO -->
<section class="slide">
  <div class="topbar"><span class="kicker">2 • Custom 6×6 Gridworld &amp; Native Pygame Studio</span><span class="slide-num">03 / 13</span></div>
  <div class="grid-2">
    <div style="display:flex; flex-direction:column; gap:14px;">
      <div class="card">
        <h3>Canonical Map Mechanics</h3>
        <ul>
          <li><b>Start <code>S=(0,0)</code></b> to <b>Terminal Goal <code>G=(5,5)</code></b> (<code>+10.0</code>).</li>
          <li><b>9 Fixed Obstacles <code>X</code>:</b> wall/boundary collisions leave agent in place with <code>-0.5</code> penalty.</li>
          <li><b>2 Single-Use Collectibles:</b> <code>C0=(5,0)</code> and <code>C1=(0,5)</code> award <code>+2.0</code> on first pickup only; revisits cost <code>-0.1</code>.</li>
          <li><b>27 Walkable Cells</b> verified connected via BFS.</li>
        </ul>
      </div>
      <div class="card card-indigo">
        <h3>Strategic Corridor Trade-Offs ($\gamma = 0.99$)</h3>
        <ul>
          <li><b>Direct Central Route (10 steps):</b> 0 collectibles $\rightarrow$ <b>+9.10</b> ($V = 8.38$).</li>
          <li><b>Optimal <code>C0</code> Route (12 steps):</b> collects <code>C0</code> $\rightarrow$ <b>+11.00</b> ($V^* = 9.924$).</li>
          <li><b>Full <code>C0+C1</code> Detour (24 steps):</b> <b>+11.90</b> undiscounted, but discounted $V = 9.512 &lt; 9.924$!</li>
        </ul>
      </div>
    </div>
    <div class="fig-box fig-dark">
      <img src="{fig}/gui_studio_preview.png" alt="Pygame RL Studio">
    </div>
  </div>
</section>

<!-- SLIDE 4: FORMAL MDP -->
<section class="slide">
  <div class="topbar"><span class="kicker">3 • Formal MDP Formulation</span><span class="slide-num">04 / 13</span></div>
  <h2>Preserving the Markov Property with Collectible Bitmasks</h2>
  <div class="grid-2">
    <div class="card">
      <h3>State Space $\mathcal{{S}}$ (144 Discrete States)</h3>
      <p>Single-use collectibles make bare $(r, c)$ coordinates non-Markovian. Embedding the 2-bit <code>collected_mask</code> $m \in \{{00, 01, 10, 11\}}$ restores strict Markov dynamics:</p>
      <div class="eq">$$s = (r, c, m), \quad \text{{id}} = (6r + c)\times 4 + m \in \{{0,\dots,143\}}$$</div>
      <ul>
        <li><b>104 reachable states</b> from <code>(0, 0, 00)</code>.</li>
        <li><b>36 obstacle states</b> + <b>4 impossible pre-pickup states</b>.</li>
        <li><b>Actions $\mathcal{{A}}$:</b> <code>0:LEFT</code>, <code>1:DOWN</code>, <code>2:RIGHT</code>, <code>3:UP</code>.</li>
      </ul>
    </div>
    <div class="card">
      <h3>Mutually Exclusive Rewards &amp; Horizon Semantics</h3>
      <table>
        <tr><th>Transition Event</th><th>Reward</th><th>Flags</th></tr>
        <tr><td>Enter Goal <code>(5, 5)</code></td><td><b>+10.0</b></td><td><code>terminated = True</code></td></tr>
        <tr><td>First-time <code>C0</code> or <code>C1</code></td><td><b>+2.0</b></td><td>mask bit set</td></tr>
        <tr><td>Normal step / revisit</td><td><b>-0.1</b></td><td><code>False</code></td></tr>
        <tr><td>Obstacle / boundary hit</td><td><b>-0.5</b></td><td>stays in place</td></tr>
      </table>
      <p style="margin-top:12px;"><b>Termination vs. Truncation (<code>max_steps = 60</code>):</b> Timeout sets <code>truncated = True</code> (never counted as goal success; TD still bootstraps future value).</p>
    </div>
  </div>
</section>

<!-- SLIDE 5: ARCHITECTURE -->
<section class="slide">
  <div class="topbar"><span class="kicker">4 • Software Architecture &amp; Verification</span><span class="slide-num">05 / 13</span></div>
  <h2>Clean Modular Design Backed by 71 Automated Tests</h2>
  <div class="grid-2">
    <div class="card">
      <h3>Repository Modules</h3>
      <ul>
        <li><code>src/env/</code> — <code>GridworldEnv</code> (shared <code>_compute_transition</code> kernel) &amp; <code>VariantGridworldEnv</code> (slip, random start, extra walls).</li>
        <li><code>src/agents/</code> — <code>ValueIterationAgent</code>, <code>QLearningAgent</code>, <code>REINFORCEAgent</code> with unified <code>select_action</code>, <code>save</code>, <code>load</code> &amp; CLI runners.</li>
        <li><code>src/eval/</code> &amp; <code>src/utils/seeding.py</code> — unified greedy rollout evaluator, metrics aggregator &amp; disjoint seed enforcement.</li>
        <li><code>src/viz/plots.py</code> — builds all 10 figures (300 DPI) strictly from disk CSV/JSON outputs.</li>
        <li><code>src/gui/</code> — native 3-tab Pygame Studio (Arena, Live Training Lab, Results Gallery).</li>
      </ul>
    </div>
    <div class="card card-indigo">
      <h3>Paradigm Boundary Guarantees</h3>
      <table>
        <tr><th>Feature</th><th>VI</th><th>Q-Learning</th><th>REINFORCE</th></tr>
        <tr><td>Reads <code>env.P</code></td><td>Yes</td><td><b>Forbidden*</b></td><td><b>No</b></td></tr>
        <tr><td>Function Form</td><td>Table $V,Q$</td><td>Table $Q$</td><td>MLP 5,188 params</td></tr>
        <tr><td>Update Timing</td><td>Full sweep</td><td>Per step</td><td>Per episode</td></tr>
        <tr><td>Eval Policy</td><td>$\pi^*(s)$</td><td>$\arg\max_a Q$</td><td>$\arg\max_a z_\theta$</td></tr>
      </table>
      <p style="margin-top:10px; font-size:10.8pt;">*Verified by <code>_NoPEnv</code> test fixture that raises <code>AssertionError</code> on any <code>env.P</code> access, plus <code>verify_outputs()</code> checking CSV consistency.</p>
    </div>
  </div>
</section>

<!-- SLIDE 6: VALUE ITERATION -->
<section class="slide">
  <div class="topbar"><span class="kicker">5 • Method 1 — Dynamic Programming (Value Iteration)</span><span class="slide-num">06 / 13</span></div>
  <div class="grid-2">
    <div class="card card-emerald">
      <h3>Bellman Optimality Backup</h3>
      <div class="eq">$$Q_k(s,a) = \sum_{{s',r}} P(s',r \mid s,a)\big[r + \gamma(1 - \mathbb{{I}}_{{\text{{term}}}})V_{{k-1}}(s')\big]$$</div>
      <div class="eq">$$V_k(s) = \max_{{a \in \mathcal{{A}}}} Q_k(s,a), \quad \text{{stop when }} \|V_k - V_{{k-1}}\|_\infty &lt; 10^{{-6}}$$</div>
      <ul>
        <li><b>Exact Convergence:</b> <b>19 iterations</b> (final Bellman residual = <code>0.000e+00</code>).</li>
        <li><b>Runtime (20 repeats):</b> median <b>5.45 ms</b> (<code>0.00545 s</code>).</li>
        <li><b>Optimal Start Value:</b> $V^*(s_0) = \mathbf{{9.9240}}$, rollout reward <b>+11.00</b> in 12 steps collecting <code>C0</code>.</li>
      </ul>
    </div>
    <div class="fig-box">
      <img src="{fig}/value_function_heatmap.png" alt="Value Function Heatmap">
    </div>
  </div>
</section>

<!-- SLIDE 7: Q-LEARNING -->
<section class="slide">
  <div class="topbar"><span class="kicker">6 • Method 2 — Model-Free Tabular Q-Learning</span><span class="slide-num">07 / 13</span></div>
  <div class="grid-2">
    <div class="card card-cyan">
      <h3>Off-Policy TD(0) Learning</h3>
      <div class="eq">$$Q(s_t,a_t) \leftarrow Q(s_t,a_t) + \alpha\Big[r_t + \gamma(1-\mathbb{{I}}_{{\text{{term}}}})\max_{{a'}}Q(s_{{t+1}},a') - Q(s_t,a_t)\Big]$$</div>
      <ul>
        <li><b>Hyperparameters:</b> <code>3000</code> episodes, $\alpha = 0.10$, $\gamma = 0.99$, $\varepsilon: 1.0 \to 0.05$ ($\times 0.998$/ep).</li>
        <li><b>Tie-Breaking:</b> uniform random choice across tied maxima prevents directional bias.</li>
        <li><b>Result across 5 seeds:</b> <b>5 / 5 seeds</b> converge to the exact DP global optimum (<b>11.00 ± 0.00</b>, 12 steps, 0 collisions) in <b>0.64 s/seed</b>!</li>
        <li>Reaches 90% rolling training success at episode <b>266.8 ± 21.6</b>.</li>
      </ul>
    </div>
    <div class="fig-box">
      <img src="{fig}/q_learning_training_reward.png" alt="Q-Learning Training Reward">
    </div>
  </div>
</section>

<!-- SLIDE 8: REINFORCE -->
<section class="slide">
  <div class="topbar"><span class="kicker">7 • Method 3 — PyTorch REINFORCE (Policy Gradient)</span><span class="slide-num">08 / 13</span></div>
  <div class="grid-2">
    <div class="card card-rose">
      <h3>Neural Policy &amp; Return-Scaling Insight</h3>
      <ul>
        <li><b>14-Dim State Vector:</b> 6 one-hot row + 6 one-hot col + 2 collectible mask bits $\rightarrow$ <code>14→64→64→4</code> ReLU MLP + <code>Categorical(logits)</code>.</li>
        <li><b>Objective:</b> $\mathcal{{L}}(\theta) = -\sum_t \log \pi_\theta(a_t \mid s_t)\tilde{{G}}_t$, Adam ($\text{{lr}}=10^{{-3}}$), grad clip $1.0$.</li>
        <li><b>Critical Discovery:</b> Mean-centering $(G_t - \mu_G)/\sigma_G$ inside all-positive winning trajectories gives early optimal steps <i>negative</i> weights, causing greedy <code>argmax</code> loops (50% eval failure)!</li>
        <li><b>Fix — Scale-Only $\tilde{{G}}_t = G_t / (\sigma_G + \epsilon)$:</b> preserves positive signs $\rightarrow$ <b>100% greedy eval success on 5 / 5 seeds</b>!</li>
      </ul>
    </div>
    <div class="fig-box">
      <img src="{fig}/reinforce_training_reward.png" alt="REINFORCE Training Reward">
    </div>
  </div>
</section>

<!-- SLIDE 9: EXPERIMENTAL SETUP -->
<section class="slide">
  <div class="topbar"><span class="kicker">8 • Experimental Protocol &amp; Learning Dynamics</span><span class="slide-num">09 / 13</span></div>
  <div class="grid-2">
    <div class="card">
      <h3>Strict Reproducibility Design</h3>
      <ul>
        <li><b>Global Seeding:</b> <code>PYTHONHASHSEED</code>, Python <code>random</code>, NumPy, and deterministic PyTorch kernels.</li>
        <li><b>Training Seeds:</b> 5 independent runs (<code>42, 43, 44, 45, 46</code>) for Q-Learning and REINFORCE.</li>
        <li><b>Held-Out Evaluation:</b> <code>100</code> episodes on disjoint seeds <code>10000..10099</code> using deterministic greedy policies (enforced by <code>assert_disjoint_seeds</code>).</li>
        <li><b>Honest Variance Reporting:</b> Deterministic map $\Rightarrow$ 1 unique eval trajectory per policy; all $\pm$ bars report <b>inter-seed std (<code>ddof=1</code>)</b>.</li>
      </ul>
    </div>
    <div class="fig-box">
      <img src="{fig}/success_rate_vs_episodes.png" alt="Success Rate vs Episodes">
    </div>
  </div>
</section>

<!-- SLIDE 10: CANONICAL RESULTS -->
<section class="slide">
  <div class="topbar"><span class="kicker">9 • Quantitative Results &amp; Comparative Analysis</span><span class="slide-num">10 / 13</span></div>
  <div class="grid-2" style="grid-template-columns: 0.92fr 1.08fr;">
    <div class="card">
      <h3>Held-Out Summary (<code>comparison_summary.csv</code>)</h3>
      <table>
        <tr><th>Metric</th><th>Value Iter.</th><th>Q-Learning</th><th>REINFORCE</th></tr>
        <tr><td><b>Mean Reward</b></td><td><b>11.00</b></td><td><b>11.00 ± 0.00</b></td><td>9.48 ± 0.85</td></tr>
        <tr><td><b>Success Rate</b></td><td><b>100%</b></td><td><b>100% ± 0%</b></td><td><b>100% ± 0%</b></td></tr>
        <tr><td><b>Episode Steps</b></td><td>12.0</td><td>12.0 ± 0.0</td><td><b>10.4 ± 0.9</b></td></tr>
        <tr><td><b>Collectibles</b></td><td>1.00</td><td>1.00 ± 0.00</td><td>0.20 ± 0.45</td></tr>
        <tr><td><b>Collisions</b></td><td>0.00</td><td>0.00 ± 0.00</td><td>0.00 ± 0.00</td></tr>
        <tr><td><b>Train Time</b></td><td><b>0.0055 s</b></td><td>0.637 s</td><td>33.02 s</td></tr>
        <tr><td><b>Eps $\to$ 90%</b></td><td>19 iters</td><td>267 ± 22</td><td><b>218 ± 25</b></td></tr>
      </table>
      <p style="margin-top:10px; font-size:10.6pt;">4/5 REINFORCE seeds lock onto the 10-step direct path (<code>+9.10</code>); seed 46 finds the 12-step <code>C0</code> global optimum (<code>+11.00</code>).</p>
    </div>
    <div class="fig-box">
      <img src="{fig}/algorithm_comparison.png" alt="Algorithm Comparison">
    </div>
  </div>
</section>

<!-- SLIDE 11: BONUS ROBUSTNESS (OFFICIAL §6) -->
<section class="slide">
  <div class="topbar"><span class="kicker">10 • Bonus Challenge (§6) — Strictly Frozen Robustness</span><span class="slide-num">11 / 13</span></div>
  <div class="grid-2" style="grid-template-columns: 0.86fr 1.14fr;">
    <div class="card">
      <h3>3 Single-Factor Variants (5 Seeds × 100 Eps = 500)</h3>
      <p style="font-size:10.8pt; color:#94a3b8;">Zero retraining, fine-tuning, or re-planning — immutability verified programmatically on held-out seeds <code>20000..20099</code>.</p>
      <ul>
        <li><b>V1 — Start Dist Shift:</b> Frozen VI stays <b>100% (+11.10)</b>; Q-Learning drops to <code>61.0% (+3.38)</code> &amp; REINFORCE to <code>59.8% (-6.15)</code>.</li>
        <li><b>V2 — Slippery 20%:</b> VI (<code>+10.22</code>, <b>100%</b>) &amp; Q-Learning (<code>+10.17</code>, <b>100%</b>) dominate; REINFORCE drops to <code>96.8% (+6.59)</code>.</li>
        <li><b>V3 — Reward Shift (<code>C=0</code>):</b> <b>RANKING INVERSION!</b> Frozen REINFORCE jumps to <b>#1 (+9.08 ± 0.04)</b>, beating VI &amp; Q-Learning (<code>+9.00</code>)!</li>
      </ul>
    </div>
    <div class="fig-box">
      <img src="{fig}/bonus_robustness_comparison.png" alt="Bonus Robustness Comparison">
    </div>
  </div>
</section>

<!-- SLIDE 12: BONUS DELTAS & CONCRETE FAILURE CASES -->
<section class="slide">
  <div class="topbar"><span class="kicker">11 • Baseline Deltas (Δ) &amp; Concrete Failure Cases</span><span class="slide-num">12 / 13</span></div>
  <div class="grid-2" style="grid-template-columns: 0.90fr 1.10fr;">
    <div class="card card-rose">
      <h3>Logged Failure Trajectories (<code>bonus_failure_cases.json</code>)</h3>
      <ul style="font-size:11.2pt;">
        <li><b>FC-1 (V1 Start Shift — Q-Learning s42, eval 20001):</b> Spawns at <code>(3,5)</code>, collects <code>C1</code>, then oscillates infinitely <code>(3,5)↔(2,5)</code> until step-60 truncation (return <b>-3.90</b>).</li>
        <li><b>FC-2 (V2 Slip 20% — REINFORCE s42, eval 20027):</b> Slip pushes agent off its central corridor into a wall trap — <b>45 collisions</b>, truncated (return <b>-24.00</b>).</li>
        <li><b>FC-3 (V1 Start Shift — REINFORCE s42, eval 20001):</b> Unseen start <code>(3,5)</code> collides <code>DOWN</code> into <code>(4,5)</code> <b>60 times</b> (return <b>-30.00</b>).</li>
        <li><b>FC-4 (V3 Reward C=0 — VI / Q-Learning):</b> Pays 2 extra step costs detouring to <code>C0</code> (<b>+9.00</b> vs. REINFORCE <b>+9.10</b>).</li>
      </ul>
    </div>
    <div class="fig-box">
      <img src="{fig}/bonus_robustness_deltas.png" alt="Bonus Robustness Deltas">
    </div>
  </div>
</section>

<!-- SLIDE 13: CONCLUSIONS, TEAM & DEMO -->
<section class="slide">
  <div class="topbar"><span class="kicker">12 • Conclusions, Team Contributions &amp; Live Demo</span><span class="slide-num">13 / 13</span></div>
  <div class="grid-2">
    <div class="card card-emerald">
      <h3>Key Conclusions &amp; Team Ownership</h3>
      <ul>
        <li><b>Most Robust Overall:</b> <b>Value Iteration</b> (<code>5.45 ms</code>, <b>100%</b> success across all 4 conditions) thanks to full 144-state backups.</li>
        <li><b>Best Model-Free Learner:</b> <b>Tabular Q-Learning</b> (exact <code>+11.00</code> on 5/5 seeds, <b>100%</b> on 20% slip).</li>
        <li><b>Ranking Flip Proof:</b> <b>REINFORCE</b> ranks <b>#1</b> on <code>V3: Reward (C=0)</code> (<code>+9.08</code> vs <code>+9.00</code>) because its direct path ignores the devalued collectible.</li>
      </ul>
      <div class="eq" style="font-size:10.5pt; margin-top:10px;">
        <b>Mohammed Ayman (<code>23101455</code>):</b> Env/MDP, VI, §6 Bonus, Pygame Studio, Report<br>
        <b>Jana Hegazy (<code>23101377</code>):</b> Q-Learning, REINFORCE, Eval/Seeding/Plots Pipeline
      </div>
    </div>
    <div class="card card-indigo">
      <h3>Live Pygame Studio Demo &amp; Reproducibility</h3>
      <div class="eq"><code>python scripts/run_gui.py</code></div>
      <ul>
        <li><b>Tab 1 (Arena):</b> Play manually or run frozen VI / Q-Learning / REINFORCE across Baseline &amp; all 3 official Bonus variants + live wall editor!</li>
        <li><b>Tab 2 (Training Lab):</b> Train any method live at 60 FPS &amp; deploy to Arena.</li>
        <li><b>Tab 3 (Results):</b> Inspect all CSV tables (incl. §6 $\Delta$ &amp; 95% CI) &amp; 10 300-DPI figures.</li>
      </ul>
      <p style="font-size:10.5pt; color:#94a3b8; margin-top:8px;">Reproduce all data: <code>python scripts/run_experiments.py</code> &amp; <code>python scripts/run_bonus_robustness.py</code> &amp; <code>pytest</code> (<b>71 passed</b>).</p>
    </div>
  </div>
</section>

<script src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"></script>
<script>
document.addEventListener("DOMContentLoaded", function() {{
  if (window.renderMathInElement) {{
    renderMathInElement(document.body, {{
      delimiters: [
        {{left: "$$", right: "$$", display: true}},
        {{left: "$", right: "$", display: false}}
      ],
      throwOnError: false
    }});
  }}
}});
</script>
</body>
</html>
"""
    docs_pdf = ROOT / "docs" / "presentation_slides.pdf"
    pres_pdf = ROOT / "presentation" / "presentation_slides.pdf"
    print_html_to_pdf(slides_html, docs_pdf, base_dir=ROOT / "docs")
    pres_pdf.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(docs_pdf, pres_pdf)
    return docs_pdf


def main() -> None:
    report_pdf = build_report_pdf()
    slides_pdf = build_presentation_pdf()
    print(f"Generated report PDF: {report_pdf} ({report_pdf.stat().st_size:,} bytes)")
    print(f"Generated slides PDF: {slides_pdf} ({slides_pdf.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
