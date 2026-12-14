"""Stage 4 — explainable report renderer (self-contained HTML + JSON).

  from report import save_report
  save_report(explanation, slice_png_path_or_array, out_html_path)

The HTML embeds everything (CSS + slice/heatmap figure as base64) so it renders
in any viewer and prints to PDF from the browser. Matches Phase-10 format.
"""

from __future__ import annotations

import base64
import html
import io
import json
from pathlib import Path

RISK_COLOR = {"LOW": "#84ae92", "MODERATE": "#d3ab64", "HIGH": "#d97676"}


def _fig_b64(slice_rgb, grid) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.6), facecolor="#1d1d1f")
    for panel, title in zip(ax, ("MRI slice", "Patch importance")):
        panel.set_facecolor("#1d1d1f")
        panel.set_title(title, color="#b0b0b6", fontsize=10, pad=10)
        panel.axis("off")
    ax[0].imshow(slice_rgb, cmap="gray" if slice_rgb.ndim == 2 else None)
    ax[1].imshow(slice_rgb, cmap="gray" if slice_rgb.ndim == 2 else None)
    im = ax[1].imshow(grid, cmap="Greens", alpha=0.48,
                      extent=(0, slice_rgb.shape[1], slice_rgb.shape[0], 0),
                      vmin=0, vmax=1)
    fig.colorbar(im, ax=ax[1], fraction=0.046, pad=0.03, label="relative importance")
    fig.tight_layout(pad=1.2)
    buf = io.BytesIO(); plt.savefig(buf, dpi=140, facecolor=fig.get_facecolor()); plt.close()
    return base64.b64encode(buf.getvalue()).decode()


def _fmt_value(value) -> str:
    if isinstance(value, bool):
        return html.escape(str(value))
    try:
        return f"{float(value):.3f}"
    except (TypeError, ValueError):
        return html.escape(str(value))


def _bar(label, val, color):
    label_text = html.escape(str(label).replace("_", " "))
    color_value = html.escape(str(color), quote=True)
    percentage = max(0.0, min(float(val) * 100, 100.0))
    return (f"<div class='metric-row'><span class='metric-label'>{label_text}</span>"
            f"<div class='metric-track'><div class='metric-fill' style='width:{percentage:.1f}%;background:{color_value}'></div></div>"
            f"<span class='metric-value'>{percentage:.1f}%</span></div>")


def render_html(exp: dict, slice_rgb, grid) -> str:
    import numpy as np

    risk = exp["risk"]
    risk_color = RISK_COLOR[risk]
    risk_label = {"LOW": "Low risk", "MODERATE": "Moderate risk", "HIGH": "High risk"}[risk]
    subject = html.escape(str(exp["subject"]))
    figure = _fig_b64(slice_rgb, np.array(grid))
    probabilities = "".join(
        _bar(name.title(), value, RISK_COLOR[name])
        for name, value in exp["probabilities"].items()
    )
    mri_classes = "".join(
        _bar(name, value, "#84ae92")
        for name, value in exp["mri"]["probs_4class"].items()
    )
    regions = "".join(
        f"<li><strong>{html.escape(str(item['region']).replace('-', ' '))}</strong>"
        f"<span>{float(item['importance']):.1%} relative change</span></li>"
        for item in exp["mri"]["top_regions"]
    ) or "<li>No focal region available</li>"
    cognitive_rows = "".join(
        f"<tr><td>{html.escape(str(name).replace('_', ' '))}</td>"
        f"<td>{_fmt_value(value)}</td></tr>"
        for name, value in exp["cognitive"]["features"].items()
    )
    indicators = "".join(
        f"<li><strong>{html.escape(str(item['input']).replace('_', ' '))}</strong>"
        f"<span>{float(item['drop']):.1%} influence</span></li>"
        for item in exp["cognitive"]["top_indicators"]
    ) or "<li>No feature ranking available</li>"
    recommendations = "".join(
        f"<li>{html.escape(str(item))}</li>"
        for item in exp["recommendations"]
    )
    calibration_note = exp.get("calibration_note")
    calibration = (
        f"<div class='notice'><strong>Calibration note</strong> "
        f"{html.escape(str(calibration_note))}</div>"
        if calibration_note else ""
    )
    mri_weight = float(exp["fusion"]["mri_contribution"])
    cognitive_weight = float(exp["fusion"]["cognitive_contribution"])
    confidence = float(exp["confidence"])
    margin = float(exp["margin"])
    disclaimer = html.escape(str(exp["disclaimer"]))

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NeuroVision AI screening report — {subject}</title>
<style>
:root {{ color-scheme: dark; --page:#141415; --surface:#1d1d1f; --raised:#252527; --line:rgba(237,237,237,.09); --text:#ededed; --secondary:#b0b0b6; --muted:#85858b; --accent:#84ae92; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--page); color:var(--text); font:14px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif; font-feature-settings:"tnum" 1; }}
.page {{ width:min(100%, 1040px); margin:0 auto; padding:32px 24px 48px; }}
header {{ padding-bottom:20px; border-bottom:1px solid var(--line); margin-bottom:20px; }}
h1 {{ margin:0; font-size:28px; line-height:1.2; font-weight:500; }}
.subtitle {{ margin:8px 0 0; color:var(--secondary); }}
.card {{ margin:16px 0; padding:20px; background:var(--surface); border:1px solid var(--line); border-radius:12px; }}
h2 {{ display:flex; justify-content:space-between; align-items:baseline; gap:12px; margin:0 0 16px; font-size:16px; font-weight:500; }}
h2 small {{ color:var(--secondary); font-size:12px; font-weight:400; }}
.notice {{ margin:12px 0; padding:12px 16px; border:1px solid rgba(211,171,100,.32); border-radius:8px; color:#e5d3ad; background:#211f1a; font-size:13px; }}
.notice strong {{ display:block; margin-bottom:4px; color:#f0dfbb; font-weight:600; }}
.risk {{ color:{risk_color}; font-size:36px; line-height:1.1; font-weight:500; }}
.meta {{ margin:8px 0 18px; color:var(--secondary); font-size:13px; }}
.metric-row {{ display:grid; grid-template-columns:150px minmax(80px,1fr) 56px; align-items:center; gap:12px; margin:10px 0; }}
.metric-label {{ color:var(--secondary); }}
.metric-track {{ height:8px; overflow:hidden; background:var(--raised); border-radius:8px; }}
.metric-fill {{ height:100%; border-radius:8px; }}
.metric-value {{ color:var(--text); text-align:right; font-variant-numeric:tabular-nums; }}
.contribution {{ display:grid; grid-template-columns:1fr 1fr; gap:12px; margin:12px 0; }}
.contribution div {{ padding:12px; background:var(--raised); border-radius:8px; }}
.contribution strong {{ display:block; margin-top:4px; font-size:20px; font-weight:500; font-variant-numeric:tabular-nums; }}
img {{ display:block; width:100%; height:auto; border-radius:8px; }}
ul {{ margin:0; padding-left:20px; color:var(--secondary); }}
li {{ margin:8px 0; }}
li span {{ display:block; color:var(--muted); font-size:12px; }}
table {{ width:100%; border-collapse:collapse; }}
th,td {{ padding:8px 10px; border-bottom:1px solid var(--line); text-align:left; }}
th {{ color:var(--secondary); font-size:12px; font-weight:500; }}
td:last-child {{ text-align:right; font-variant-numeric:tabular-nums; }}
@media (max-width:640px) {{ .page {{ padding:24px 16px 32px; }} .card {{ padding:16px; }} .metric-row {{ grid-template-columns:112px minmax(48px,1fr) 48px; gap:8px; font-size:12px; }} h1 {{ font-size:24px; }} }}
@media print {{ :root {{ color-scheme:light; --page:#fff; --surface:#fff; --raised:#f4f4f5; --line:rgba(0,0,0,.12); --text:#171717; --secondary:#525252; --muted:#737373; }} body {{ background:#fff; color:#171717; }} .page {{ width:100%; padding:0; }} .card {{ break-inside:avoid; }} .notice {{ color:#45371e; background:#fcf8ee; }} }}
</style>
</head>
<body><main class="page">
<header><h1>NeuroVision AI</h1><p class="subtitle">Screening report · Subject {subject}</p></header>
<div class="notice"><strong>Screening disclaimer</strong>{disclaimer}</div>
<section class="card"><h2>Risk estimate <small>Subject {subject}</small></h2>
<div class="risk">{risk_label}</div>
<p class="meta">Model confidence {confidence:.1%} · Margin {margin:.1%}</p>
{probabilities}
{calibration}
</section>
<section class="card"><h2>Input contribution</h2>
<div class="contribution"><div>MRI<strong>{mri_weight:.1%}</strong></div><div>Cognitive<strong>{cognitive_weight:.1%}</strong></div></div>
</section>
<section class="card"><h2>MRI analysis</h2><img src="data:image/png;base64,{figure}" alt="Axial MRI slice and patch importance overlay">
<h2 style="margin-top:24px">MRI class probabilities</h2>{mri_classes}
<h2 style="margin-top:24px">Regions with the largest effect</h2><ul>{regions}</ul></section>
<section class="card"><h2>Cognitive results</h2><table><thead><tr><th>Feature</th><th>Value</th></tr></thead><tbody>{cognitive_rows}</tbody></table>
<h2 style="margin-top:24px">Features with the largest effect</h2><ul>{indicators}</ul></section>
<section class="card"><h2>Suggested next steps</h2><ul>{recommendations}</ul></section>
</main></body></html>"""
def save_report(exp: dict, slice_rgb, out_path: str | Path) -> Path:
    import numpy as np
    out_path = Path(out_path)
    html = render_html(exp, slice_rgb, np.array(exp["mri"]["grid"]))
    out_path.write_text(html)
    out_path.with_suffix(".json").write_text(json.dumps(exp, indent=2, default=float))
    return out_path
