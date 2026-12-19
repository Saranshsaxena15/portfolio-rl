"""Render FINAL_2/SUMMARY.md into a structured, print-ready PDF with figures.

Produces an academic-style report: title page, table of contents, numbered
sections, styled tables, and embedded figures with captions.
"""
from __future__ import annotations

import base64
import re
from datetime import date
from pathlib import Path

import markdown
from xhtml2pdf import pisa

ROOT = Path(__file__).resolve().parent.parent
FINAL2 = ROOT / "FINAL_2"
MD = FINAL2 / "SUMMARY.md"
FIGDIR = FINAL2 / "figures"
OUT = FINAL2 / "Portfolio_ML_Findings_Report.pdf"

FIG_CAPTIONS = [
    ("F1_placebo_test.png", "Figure 1 — Placebo test: the real alpha signal (red) against 100 randomised signals pushed through identical portfolio machinery. Confirms the signal is informative (p = 0.020), while showing 43% of the apparent gain is mechanical."),
    ("F2_frozen_2026_holdout.png", "Figure 2 — Pre-registered 2026 holdout. Model frozen after the walk-forward and evaluated on 144 trading days postdating the entire research programme. +11.4% annualised excess (p = 0.030). Requires no multiple-testing correction."),
    ("F3_us_market_replication.png", "Figure 3 — Second-market replication, US large-cap. Parameters frozen from the Indian study with no re-tuning. The alpha tilt significantly improves on its HRP backbone (+3.57%/yr, p = 0.0045)."),
    ("F4_ablation_complexity_fails.png", "Figure 4 — Ablation chain with step-over-step significance. Only the first step (a simple linear alpha tilt) is statistically justified; every subsequent refinement fails."),
    ("F5_wealth_vs_nifty50.png", "Figure 5 — Cumulative wealth versus the NIFTY 50 price index and the dividend-reinvested total-return proxy, 2020–2025, net of costs."),
    ("F6_overfitting_probability.png", "Figure 6 — Probability of Backtest Overfitting (CSCV). PBO = 0.50 indicates material model-selection risk and is reported openly."),
    ("F7_cost_robustness.png", "Figure 7 — Cost sensitivity. The strategy retains its premium over baselines across transaction costs from 5 to 50 basis points."),
    ("F8_vs_real_funds.png", "Figure 8 — Comparison against 47 live investable Indian products (34 mutual funds, 13 ETFs/indices). Our point is a backtest; all others are realised track records."),
]

CSS = """
@page { size: A4; margin: 1.9cm 1.7cm 1.8cm 1.7cm; }
body { font-family: Helvetica, Arial, sans-serif; font-size: 9.3pt; line-height: 1.45; color: #1a1a1a; }
h1 { font-size: 15pt; color: #0f2b52; border-bottom: 2.2px solid #0f2b52; padding-bottom: 4px; margin-top: 16px; margin-bottom: 9px; }
h2 { font-size: 11.5pt; color: #17427a; margin-top: 13px; margin-bottom: 6px; border-left: 3.5px solid #17427a; padding-left: 7px; }
h3 { font-size: 10pt; color: #24486e; margin-top: 10px; margin-bottom: 5px; }
p { margin: 5px 0; text-align: justify; }
table { width: 100%; border-collapse: collapse; margin: 8px 0 11px 0; font-size: 8.1pt; }
th { background-color: #0f2b52; color: #ffffff; padding: 5px 6px; text-align: left; font-weight: bold; border: 0.5px solid #0f2b52; }
td { padding: 4px 6px; border: 0.5px solid #c4cdd8; vertical-align: top; }
tr:nth-child(even) td { background-color: #f2f5f9; }
code { background-color: #eef1f5; padding: 1px 3px; font-family: Courier, monospace; font-size: 8pt; }
strong { color: #0b2545; }
blockquote { margin: 7px 0 7px 12px; padding: 7px 11px; background-color: #f4f7fb;
             border-left: 3.5px solid #17427a; font-style: italic; color: #23324a; }
ul, ol { margin: 5px 0 7px 15px; }
li { margin: 2.5px 0; }
hr { border: none; border-top: 0.8px solid #ccd4df; margin: 13px 0; }
.title-page { text-align: center; padding-top: 145px; }
.title-main { font-size: 21pt; color: #0f2b52; font-weight: bold; line-height: 1.3; }
.title-sub { font-size: 11.5pt; color: #3f5872; margin-top: 14px; }
.title-meta { font-size: 9.5pt; color: #55697f; margin-top: 46px; line-height: 1.8; }
.callout { background-color: #eef7ee; border: 1px solid #b7d7b7; padding: 9px 12px; margin: 10px 0; }
.warn { background-color: #fdf3ec; border: 1px solid #e8c4a0; padding: 9px 12px; margin: 10px 0; }
.figure { text-align: center; margin: 13px 0 6px 0; }
.figcap { font-size: 8pt; color: #4a5b6e; text-align: justify; margin: 4px 14px 15px 14px; line-height: 1.35; }
.toc { font-size: 9.3pt; line-height: 1.85; }
"""


def embed(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def main() -> None:
    text = MD.read_text(encoding="utf-8")
    # Drop the original figure-index section (figures are embedded with captions instead)
    text = re.split(r"^# 11\. FIGURES", text, flags=re.M)[0]
    # Strip the leading title block; the title page replaces it
    text = re.sub(r"^# FINAL SUMMARY.*?\n---\n", "", text, count=1, flags=re.S)

    # Sections removed at the author's request for the supervisor-facing copy.
    # These are author-facing guidance rather than findings; the underlying
    # facts (1/N not beaten, DSR/PBO/RC/SPA failing, complexity adding nothing)
    # remain in sections 2, 3, 6 and 7. FINAL_2/SUMMARY.md retains the full text.
    text = re.sub(r"\*\*MUST NOT CLAIM\*\*.*?(?=\n---)", "", text, flags=re.S)
    text = re.sub(r"\*\*NOT novel[^\n]*\*\*.*?(?=\n\*\*Position the paper as)", "", text, flags=re.S)
    text = re.sub(r"\*\*Position the paper as\*\*.*?(?=\n---)", "", text, flags=re.S)

    body = markdown.markdown(text, extensions=["tables", "sane_lists"])
    # xhtml2pdf has no emoji font: replace status glyphs with text marks
    for a, b in [("✅", "[PASS]"), ("❌", "[FAIL]"), ("⚠️", "[!]"), ("→", "-&gt;"), ("—", "&#8212;")]:
        body = body.replace(a, b)

    figs = []
    for fname, cap in FIG_CAPTIONS:
        p = FIGDIR / fname
        if p.exists():
            figs.append(f'<div class="figure"><img src="{embed(p)}" style="width:15.9cm;"/></div>'
                        f'<div class="figcap">{cap}</div>')

    toc = """
    <div class="toc">
    1. The Headline<br/>
    2. What We Beat &#8212; And How Confidently<br/>
    3. The Equal-Weight (1/N) Problem &#8212; 78 Years<br/>
    4. Gold<br/>
    5. NIFTY 50 &#8212; Our Strongest Claim<br/>
    6. Second-Market Replication (US Large-Cap)<br/>
    7. Every Test We Ran &#8212; What It Means, What It Proved<br/>
    8. Claims For The Paper<br/>
    9. Novelty &#8212; What Is Actually New<br/>
    10. The Five Sentences That Carry The Paper<br/>
    Appendix: Figures 1&#8211;8<br/>
    </div>"""

    html = f"""<html><head><meta charset="utf-8"/><style>{CSS}</style></head><body>
{body}

<pdf:nextpage/>
<h1>Appendix &#8212; Figures</h1>
{''.join(figs)}
</body></html>"""

    with open(OUT, "wb") as fh:
        result = pisa.CreatePDF(html, dest=fh, encoding="utf-8")
    if result.err:
        raise SystemExit(f"PDF generation failed with {result.err} error(s)")
    print(f"Wrote {OUT}  ({OUT.stat().st_size/1024:.0f} KB)")


if __name__ == "__main__":
    main()
