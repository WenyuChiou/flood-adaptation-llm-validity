"""Methods schematic: LLM elicitation prompt-design flowchart.

Run from repo root:
    python src/fig_prompt_design.py
"""
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from floodllm.figures import style as figstyle

figstyle.apply_style()


EDGE = "#888888"
MAIN_ARROW = "#444444"
DASH_ARROW = "#888888"


def tint(color, alpha=0.14):
    return to_rgba(color, alpha)


def add_box(
    ax,
    x,
    y,
    w,
    h,
    title,
    body=None,
    *,
    facecolor="white",
    edgecolor=EDGE,
    linestyle="-",
    title_size=7.8,
    body_size=6.2,
    title_lines=1,
    body_mono=False,
    linewidth=0.75,
):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.55,rounding_size=1.15",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        linestyle=linestyle,
    )
    ax.add_patch(patch)
    ax.text(
        x + 1.35,
        y + h - 1.55,
        title,
        ha="left",
        va="top",
        fontsize=title_size,
        fontweight="bold",
        linespacing=1.05,
    )
    if body:
        ax.text(
            x + 1.35,
            y + h - 1.55 - 2.25 * title_lines,
            body,
            ha="left",
            va="top",
        fontsize=body_size,
            fontfamily="monospace" if body_mono else None,
            linespacing=1.02,
        )
    return patch


def arrow(ax, start, end, *, color=MAIN_ARROW, linestyle="-", mutation_scale=8.5):
    arr = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=mutation_scale,
        linewidth=0.8,
        color=color,
        linestyle=linestyle,
        shrinkA=0,
        shrinkB=0,
    )
    ax.add_patch(arr)
    return arr


def main(arm="nothink", model="figure3"):
    fig, ax = plt.subplots(figsize=(figstyle.W15, 215 * figstyle.MM))
    ax.set_axis_off()
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)

    node1_body = (
        "supplied attributes only -> age, gender, race,\n"
        "education, English, income, housing-cost burden,\n"
        "employment, tenure & dwelling, flood zone (SFHA),\n"
        "household size, years at address, flood experience"
    )
    add_box(
        ax,
        7,
        90.9,
        55,
        7.9,
        "Surveyed household record",
        node1_body,
        title_size=6.35,
        body_size=4.65,
    )

    withheld_body = (
        "survey answers\n"
        "MG / NMG group label\n"
        "population distribution"
    )
    add_box(
        ax,
        67,
        88.6,
        28,
        9.8,
        "WITHHELD (answer-blind,\nprofile-only):",
        withheld_body,
        facecolor=tint(figstyle.OI["vermillion"], 0.13),
        edgecolor="#6b2c1b",
        title_size=5.65,
        body_size=4.9,
        title_lines=2,
        linewidth=0.85,
    )
    arrow(ax, (67.0, 92.3), (63.7, 92.3), color=figstyle.OI["vermillion"], mutation_scale=7.0)
    ax.plot(63.1, 92.3, marker="x", markersize=5.2, markeredgewidth=1.1, color=figstyle.OI["vermillion"])

    persona_body = (
        "You are a household living in the Passaic River Basin (PRB)... [repeated major\n"
        "flooding: Hurricane Irene 2011, Hurricane Ida 2021].\n"
        "Your household:\n"
        " - age {band}; gender {g}; race {r}; education {edu}; English {prof}\n"
        " - income {band}; housing-cost burden {>30% | <30%};\n"
        "   employment {status}\n"
        " - tenure {owner | renter} in a {single-family | ...};\n"
        "   flood zone {SFHA | not}\n"
        " - household size {n}; years at address {band}\n"
        " - flood experience {never | experienced; recency {band};\n"
        "   financial loss {yes|no}}\n"
        "Respond to the questions below as this household."
    )
    add_box(
        ax,
        8,
        68.4,
        84,
        18.6,
        "Persona prefix (reused across all item blocks)",
        persona_body,
        facecolor=tint(figstyle.OI["sky"], 0.13),
        edgecolor=EDGE,
        body_mono=True,
        body_size=4.55,
        title_size=6.5,
    )
    arrow(ax, (34.5, 90.9), (50.0, 87.0))

    measurement_body = (
        "The following <k> statements are about\n"
        "<construct framing>.\n"
        "(This says WHAT they are about; it does\n"
        "NOT suggest how to answer.)\n"
        "\n"
        "Answer AS this household. For EACH statement,\n"
        "first THINK in one sentence\n"
        "(reason from YOUR situation to the statement),\n"
        "then give your rating.\n"
        "\n"
        "Output ONE line per statement, EXACTLY:\n"
        "ITEM <n> | think:\n"
        "<one-sentence first-person reasoning> |\n"
        "score: <1-5;\n"
        "1=Strongly Disagree ... 5=Strongly Agree>\n"
        "\n"
        "Statements:\n"
        ' 1) "<item 1 text>"   ...\n'
        ' <k>) "<item k text>"'
    )
    add_box(
        ax,
        25.5,
        36.7,
        45,
        28.2,
        "Item block, repeated for 5 constructs (SC, PA, TP,\nCP, SP) + 1 adaptation-action block, x 3 runs",
        measurement_body,
        facecolor=tint(figstyle.OI["orange"], 0.13),
        edgecolor=EDGE,
        body_mono=True,
        body_size=4.05,
        title_size=5.55,
        title_lines=2,
    )
    arrow(ax, (50.0, 68.4), (50.0, 64.9))

    example_body = (
        "ITEM 1 | think: my home is in\n"
        "the Special Flood Hazard Area\n"
        "and has flooded before, so I\n"
        "read this risk as real | score: 4"
    )
    add_box(
        ax,
        72.5,
        49.0,
        25,
        11.5,
        "illustrative output line",
        example_body,
        facecolor=tint(figstyle.OI["sky"], 0.10),
        edgecolor=EDGE,
        body_mono=True,
        body_size=3.55,
        title_size=5.15,
    )

    ablation_body = (
        "drop the  think: <...> |\n"
        "segment; everything else\n"
        "identical:\n"
        "ITEM <n> | score: <1-5>"
    )
    add_box(
        ax,
        3,
        45.2,
        21.5,
        11.6,
        "no-think ablation\n(score-only)",
        ablation_body,
        facecolor="#eeeeee",
        edgecolor=DASH_ARROW,
        linestyle=(0, (3, 2)),
        body_mono=True,
        body_size=3.65,
        title_size=5.2,
        title_lines=2,
    )
    arrow(ax, (25.5, 52.0), (24.5, 52.0), color=DASH_ARROW, linestyle=(0, (3, 2)), mutation_scale=7.5)

    add_box(
        ax,
        28,
        27.0,
        44,
        6.8,
        "Parse",
        "one integer 1-5 per item (regex on the | score: field)",
        title_size=6.2,
        body_size=5.0,
    )
    arrow(ax, (50.0, 36.7), (50.0, 33.8))

    add_box(
        ax,
        23,
        15.7,
        54,
        8.5,
        "Per-household item matrix",
        "-> CFA (reliability) and SEM (structure),\nhuman vs AI-generated household",
        title_size=6.25,
        body_size=5.0,
    )
    arrow(ax, (50.0, 27.0), (50.0, 24.2))

    figstyle.save(fig, "fig_prompt_design", model)


if __name__ == "__main__":
    main()
