"""Create the framework diagram (PDF/PNG/SVG) and an editable PowerPoint version."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
DOCS.mkdir(exist_ok=True)

COL = {
    "blue": "#2F6DB3",
    "lightblue": "#DCE9F7",
    "green": "#2E7D4F",
    "lightgreen": "#DDEEDF",
    "orange": "#C76A1A",
    "lightorange": "#FBE7D2",
    "purple": "#6A4C93",
    "lightpurple": "#EBE2F5",
    "gray": "#5A5A5A",
    "lightgray": "#EFEFEF",
}


def box(ax, x, y, w, h, text, fc="#FFFFFF", ec="#333333", fs=9, bold=False, rounded=True):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.08" if rounded else "square,pad=0.01",
        linewidth=1.3, edgecolor=ec, facecolor=fc,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", color="#111111", wrap=False)
    return patch


def arrow(ax, start, end, color="#333333", lw=1.4, style="-|>", rad=0.0):
    a = FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=12,
                        linewidth=lw, color=color, connectionstyle=f"arc3,rad={rad}")
    ax.add_patch(a)


def draw() -> None:
    fig, ax = plt.subplots(figsize=(14, 6.2))
    ax.set_xlim(0, 14)
    ax.set_ylim(3.1, 8.6)
    ax.axis("off")

    # Title bands
    ax.text(0.25, 8.38, "PrimeKGL-GraphRAG: knowledge-guided diagnosis with a graph agent and a graph-token language model",
            fontsize=13, fontweight="bold", va="top")

    # Panel 1: patient + KG
    box(ax, 0.25, 6.95, 2.55, 0.75,
        "Patient observation\nobserved phenotype set $S$", fc=COL["lightblue"], ec=COL["blue"], fs=9)
    box(ax, 0.25, 5.25, 2.55, 1.25,
        "PrimeKG clinical subgraph\n$\\mathcal{G}=(\\mathcal{V},\\mathcal{E},\\mathcal{R})$\n"
        "disease | phenotype | gene | drug",
        fc=COL["lightgreen"], ec=COL["green"], fs=8.5)
    ax.text(1.52, 5.55, "present, associated, indication", fontsize=7.2, ha="center", color=COL["gray"])

    # Panel 2: agent
    ax.text(3.15, 7.98, "GraphRAG agent: multi-query decomposition", fontsize=10, fontweight="bold", color=COL["blue"])
    box(ax, 3.05, 4.95, 3.75, 2.85, "", fc="#FFFFFF", ec=COL["blue"])
    query_texts = [
        "Q1  direct phenotype evidence",
        "Q2  shared-phenotype paths (2-hop)",
        "Q3  disease-disease neighbourhood",
        "Q4  shared gene / protein evidence",
        "Q5  drug indication evidence",
    ]
    for i, t in enumerate(query_texts):
        box(ax, 3.25, 7.50 - i * 0.36, 3.35, 0.29, t, fc=COL["lightblue"], ec="#9BB7D4", fs=8.0)
    box(ax, 3.05, 5.10, 3.75, 0.52,
        "weighted merge -> top-$K$ candidates + evidence paths",
        fc=COL["lightorange"], ec=COL["orange"], fs=8.2)
    arrow(ax, (2.85, 6.55), (3.05, 6.55), color=COL["blue"])
    arrow(ax, (2.85, 5.90), (3.05, 6.20), color=COL["green"])
    arrow(ax, (4.90, 4.95), (4.90, 4.10), color=COL["orange"])

    # Panel 3: GTLM
    ax.text(7.15, 7.98, "Graph-Token Transformer (GTLM)", fontsize=10, fontweight="bold", color=COL["purple"])
    box(ax, 7.05, 4.55, 6.70, 3.25, "", fc="#FFFFFF", ec=COL["purple"])
    tokens = ["q", "c", "p", "p'", "g", "r", "f"]
    tok_labels = ["query", "cand.", "direct", "shared", "gene", "drug", "features"]
    colors = [COL["lightblue"], COL["lightgreen"], COL["lightorange"], COL["lightorange"],
              COL["lightorange"], COL["lightpurple"], COL["lightgray"]]
    ax.text(7.30, 7.55, "retrieved evidence tokens: node + relation + type + support value", fontsize=7.8, color=COL["purple"])
    for i, (t, lab, c) in enumerate(zip(tokens, tok_labels, colors)):
        x = 7.40 + i * 0.86
        box(ax, x, 6.80, 0.66, 0.46, t, fc=c, ec=COL["gray"], fs=8.5, bold=True)
        ax.text(x + 0.33, 6.60, lab, fontsize=8, ha="center")
    box(ax, 7.45, 5.55, 1.35, 0.52, "Transformer\nencoder", fc=COL["lightpurple"], ec=COL["purple"], fs=7.5)
    box(ax, 9.10, 5.55, 1.35, 0.52, "attention\npooling", fc=COL["lightpurple"], ec=COL["purple"], fs=7.5)
    box(ax, 10.75, 5.55, 1.55, 0.52, "listwise\nreranker", fc=COL["lightpurple"], ec=COL["purple"], fs=7.5)
    box(ax, 12.55, 5.55, 0.85, 0.52, "score", fc="#FFFFFF", ec=COL["purple"], fs=7.5)
    for x0, x1 in [(8.80, 9.10), (10.45, 10.75), (12.30, 12.55)]:
        arrow(ax, (x0, 5.81), (x1, 5.81), color=COL["purple"], lw=1.0)
    box(ax, 7.40, 4.80, 6.00, 0.45,
        "evidence path:  p --[present]--> d' --[present]--> p' --[present]--> d   |   d' --[associated]--> g <--[associated]-- d",
        fc="#FAFAFA", ec="#CCCCCC", fs=8.0)
    arrow(ax, (6.80, 5.36), (7.05, 5.80), color=COL["orange"], rad=-0.1)

    # Output
    box(ax, 3.05, 3.35, 3.75, 0.65,
        "Ranked diagnosis with evidence paths\n(interpretable, retrieval-augmented)",
        fc=COL["lightgreen"], ec=COL["green"], fs=8.4)
    arrow(ax, (4.90, 4.10), (4.90, 4.00), color=COL["green"])
    arrow(ax, (9.60, 4.55), (6.80, 3.80), color=COL["purple"], rad=0.12)

    fig.tight_layout()
    for ext in ("pdf", "png", "svg"):
        fig.savefig(DOCS / f"framework.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_aux() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.set_xlim(0, 7.2)
    ax.set_ylim(0, 4.0)
    ax.axis("off")
    ax.text(0.15, 3.75, "PrimeKG-PhenoDx benchmark construction", fontsize=11, fontweight="bold", va="top")
    box(ax, 0.15, 2.55, 1.55, 0.75, "PrimeKG v2.1\nnodes + edges", fc=COL["lightgreen"], ec=COL["green"], fs=8)
    box(ax, 1.95, 2.55, 1.65, 0.75, "clinical subgraph\n6 relation families", fc=COL["lightblue"], ec=COL["blue"], fs=8)
    box(ax, 3.85, 2.55, 1.55, 0.75, "disease-phenotype\nprofiles", fc=COL["lightorange"], ec=COL["orange"], fs=8)
    box(ax, 5.65, 2.55, 1.30, 0.75, "simulated\npatients", fc=COL["lightpurple"], ec=COL["purple"], fs=8)
    for x0, x1 in [(1.70, 1.95), (3.60, 3.85), (5.40, 5.65)]:
        arrow(ax, (x0, 2.92), (x1, 2.92), color=COL["gray"])
    box(ax, 0.15, 1.35, 2.10, 0.75, "60% train\n20% validation", fc="#FFFFFF", ec=COL["gray"], fs=8)
    box(ax, 2.50, 1.35, 2.10, 0.75, "20% test\n2 patients/class", fc="#FFFFFF", ec=COL["gray"], fs=8)
    box(ax, 4.85, 1.35, 2.10, 0.75, "metrics\nAcc / F1 / AUC", fc="#FFFFFF", ec=COL["gray"], fs=8)
    arrow(ax, (6.30, 2.55), (6.30, 2.10), color=COL["purple"])
    arrow(ax, (1.20, 2.55), (1.20, 2.10), color=COL["gray"])
    arrow(ax, (3.55, 2.55), (3.55, 2.10), color=COL["gray"])
    ax.text(0.15, 0.85, "Observed phenotypes are sampled from the complete profile; the model-facing KG exposes only 60% of "
            "disease-phenotype edges,\nsimulating incomplete knowledge and noisy observations.",
            fontsize=7.2, color="#333333")
    ax.text(0.15, 0.35, "Figure 2. Benchmark construction and evaluation protocol.", fontsize=7.2, color="#333333", style="italic")
    fig.tight_layout()
    for ext in ("pdf", "png", "svg"):
        fig.savefig(DOCS / f"benchmark.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_pptx() -> None:
    from pptx import Presentation
    from pptx.util import Inches, Pt
    from pptx.enum.shapes import MSO_SHAPE
    from pptx.dml.color import RGBColor
    from pptx.enum.text import PP_ALIGN

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    def add_box(x, y, w, h, text, fill, line="#333333", size=12, bold=False):
        shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
        shape.fill.solid()
        shape.fill.fore_color.rgb = RGBColor.from_string(fill.lstrip("#"))
        shape.line.color.rgb = RGBColor.from_string(line.lstrip("#"))
        shape.line.width = Pt(1.2)
        tf = shape.text_frame
        tf.clear()
        tf.margin_left = Inches(0.05)
        tf.margin_right = Inches(0.05)
        tf.margin_top = Inches(0.03)
        tf.margin_bottom = Inches(0.03)
        p = tf.paragraphs[0]
        p.text = text
        p.alignment = PP_ALIGN.CENTER
        p.font.size = Pt(size)
        p.font.bold = bold
        p.font.name = "Arial"
        p.font.color.rgb = RGBColor(0x11, 0x11, 0x11)
        return shape

    def add_arrow(x1, y1, x2, y2, color="#333333"):
        connector = slide.shapes.add_connector(1, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
        connector.line.color.rgb = RGBColor.from_string(color.lstrip("#"))
        connector.line.width = Pt(1.5)
        connector.line.end_arrowhead = True

    add_box(0.25, 5.2, 2.2, 0.85, "Patient observation\nobserved phenotypes", "#DCE9F7", "#2F6DB3", 11, True)
    add_box(0.25, 3.4, 2.2, 1.25,
            "PrimeKG clinical subgraph\ndisease / phenotype / gene / drug", "#DDEEDF", "#2E7D4F", 11, True)
    add_box(3.0, 3.6, 3.1, 2.35, "GraphRAG agent\n\nQ1 direct phenotype\nQ2 shared phenotype (2-hop)\n"
            "Q3 disease-disease\nQ4 shared gene/protein\nQ5 drug indication\n\nweighted merge -> top-K", "#FFFFFF", "#2F6DB3", 10, True)
    add_box(6.8, 3.4, 6.2, 2.55,
            "Graph-Token Transformer (GTLM)\n\n[query] [candidate] [phenotype] [shared phenotype] [gene] [drug] [features]\n\n"
            "node + relation + type + support embeddings -> Transformer encoder -> attention pooling -> listwise reranker",
            "#FFFFFF", "#6A4C93", 10, True)
    add_box(3.0, 1.6, 3.1, 0.75, "Ranked diagnosis + evidence paths", "#DDEEDF", "#2E7D4F", 11, True)
    add_box(0.25, 0.4, 6.4, 0.95,
            "Baseline: R-GCN / GraphSAGE\nsame clinical KG, global message passing, pooled phenotype embeddings, softmax classifier",
            "#EFEFEF", "#5A5A5A", 9)
    add_box(6.8, 0.4, 6.2, 0.95,
            "Evaluation: PrimeKG-PhenoDx proxy benchmark\n50 diseases x 10 patients, 60/20/20 split, 60% KG coverage, noise, 10 seeds",
            "#EFEFEF", "#5A5A5A", 9)
    add_arrow(2.45, 5.62, 3.0, 5.0, "#2F6DB3")
    add_arrow(2.45, 4.0, 3.0, 4.2, "#2E7D4F")
    add_arrow(4.55, 3.6, 4.55, 2.35, "#2E7D4F")
    add_arrow(6.1, 4.7, 6.8, 4.7, "#6A4C93")
    # title
    tb = slide.shapes.add_textbox(Inches(0.25), Inches(0.05), Inches(12.8), Inches(0.45))
    tf = tb.text_frame
    tf.text = "PrimeKGL-GraphRAG: overall architecture (editable version)"
    tf.paragraphs[0].font.size = Pt(18)
    tf.paragraphs[0].font.bold = True
    prs.save(DOCS / "framework_editable.pptx")


if __name__ == "__main__":
    draw()
    draw_aux()
    make_pptx()
    print("wrote", DOCS / "framework.pdf", "and", DOCS / "framework_editable.pptx")
