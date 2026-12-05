"""Self-contained HTML engineering report (plots embedded as base64 PNG)."""
from __future__ import annotations

import base64
import io
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from jinja2 import Template

TEMPLATE = Template("""<!doctype html><html><head><meta charset="utf-8"><title>{{ title }}</title>
<style>
body{font-family:system-ui,sans-serif;max-width:960px;margin:2rem auto;padding:0 1rem;color:#1a1a1a}
h1{border-bottom:2px solid #333;padding-bottom:.3rem} h2{margin-top:2rem}
table{border-collapse:collapse;font-size:.85rem;margin:.5rem 0} td,th{border:1px solid #ccc;padding:.25rem .6rem;text-align:right}
th{background:#f0f0f0} img{max-width:100%} .meta{color:#666;font-size:.85rem}
</style></head><body>
<h1>{{ title }}</h1><p class="meta">Generated {{ ts }}</p>
{% for s in sections %}<h2>{{ s.heading }}</h2>
{% if s.text %}<p>{{ s.text }}</p>{% endif %}
{% for t in s.tables %}{{ t|safe }}{% endfor %}
{% for im in s.images %}<img src="data:image/png;base64,{{ im }}">{% endfor %}
{% endfor %}</body></html>""")


def fig_to_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


class Report:
    def __init__(self, title: str):
        self.title, self.sections = title, []

    def add(self, heading: str, text: str = "", tables: list[pd.DataFrame] | None = None, figures: list | None = None):
        self.sections.append({
            "heading": heading, "text": text,
            "tables": [t.to_html(float_format=lambda v: f"{v:.4g}", border=0) for t in (tables or [])],
            "images": [fig_to_b64(f) for f in (figures or [])],
        })

    def save(self, path: str | Path) -> Path:
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(TEMPLATE.render(title=self.title, ts=datetime.now().strftime("%Y-%m-%d %H:%M"), sections=self.sections))
        return path


# ---- ready-made plots ---------------------------------------------------------
def plot_mesh_convergence(h, values, f_exact, label="tip deflection [mm]"):
    fig, ax = plt.subplots(figsize=(5, 3.4))
    ax.plot(h, values, "o-", label="solver")
    ax.axhline(f_exact, ls="--", c="k", label="Richardson extrapolation")
    ax.set_xlabel("element size h [m]"); ax.set_ylabel(label); ax.set_xscale("log"); ax.legend(); ax.grid(alpha=.3)
    return fig


def plot_parity(y_true, y_pred, name):
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.scatter(y_true, y_pred, s=10, alpha=.6)
    lim = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    ax.plot(lim, lim, "k--", lw=1); ax.set_xlabel(f"true {name}"); ax.set_ylabel(f"predicted {name}")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.grid(alpha=.3)
    return fig


def plot_fault_scores(scores, labels, threshold, name):
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for lab in sorted(set(labels)):
        ax.hist(scores[labels == lab], bins=40, alpha=.55, label=lab, log=True)
    ax.axvline(threshold, c="r", ls="--", label="threshold")
    ax.set_xlabel(f"{name} anomaly score"); ax.legend(fontsize=7)
    return fig
