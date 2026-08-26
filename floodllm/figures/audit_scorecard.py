"""The one slide the figure set did not have: what each axis of the audit concludes, side by side.

RQ2 audits the LLM-generated households along three axes -- distribution, structure, equity -- behind
a measurement gate. Each axis has its own conventional check, and the paper's point is not that any
one of them fails. It is that the check a researcher would actually run AT a given axis is passed,
and the failure only becomes visible at the next one. Told across four separate result figures that
point is available but never stated; this states it.

Deliberately carries NO coefficient. Not CFI, not AVE, not a loading. The audience for this figure
is a flood adaptation audience and the claim is about what survives for adaptation research, so the
cells hold verdicts and one plain consequence each. The numbers live in the supplement, and the
result figures (G1-G4) carry the ones a talk needs.

Run:  PYTHONPATH=. python -m floodllm.figures.audit_scorecard
Writes to outputs/human_vs_gemma/figures/.
"""
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from floodllm.figures import style as F
from floodllm.paths import ROOT

warnings.filterwarnings("ignore")
F.apply_style()

OUT = ROOT / "outputs" / "human_vs_gemma" / "figures"

PASS_FC, PASS_EC = "#cfe8d5", "#2b8a3e"
FAIL_FC, FAIL_EC = "#f7d3cd", "#c0392b"

# (axis, the check a researcher runs at that axis, verdict, what it means for adaptation research)
# Verdicts are the ones the supplement reports; the right-hand column is what the talk is for.
ROWS = [
    ("Measurement\n(gate)", "Reliability of each construct", True,
     "Constructs look internally consistent"),
    ("", "Fit of the measurement model", False,
     "Managed retreat cannot be measured at all"),
    ("Distribution", "Level of each decision factor", True,
     "Averages are close to the surveyed households"),
    ("", "Variation between households", False,
     "Cannot tell which households lack capacity"),
    ("Structure", "Twelve pathways, sign and existence", False,
     "Five of twelve survive; two run the wrong way"),
    ("Equity", "Difference between MG and NMG", False,
     "A disadvantage the survey does not contain"),
]


def fig_scorecard():
    n = len(ROWS)
    fig, ax = plt.subplots(figsize=(230 * F.MM, 108 * F.MM))
    ax.set_xlim(0, 100); ax.set_ylim(0, n + 1.6); ax.axis("off")

    xa, xc, xv, xm = 2.0, 20.0, 58.5, 68.5
    head_y = n + 0.75
    for x, t in ((xa, "Axis"), (xc, "The check made at that axis"), (xv, "Verdict"),
                 (xm, "What it means for adaptation research")):
        ax.text(x, head_y, t, fontsize=12, fontweight="bold", va="center", color="#333")
    ax.plot([1, 99], [head_y - 0.42] * 2, color="#333", lw=1.1)

    for i, (axis, check, ok, meaning) in enumerate(ROWS):
        y = n - i - 0.1
        if axis:
            ax.text(xa, y, axis, fontsize=12, fontweight="bold", va="center", color="#222")
            if i:
                ax.plot([1, 99], [y + 0.55] * 2, color="#ddd", lw=0.8)
        ax.text(xc, y, check, fontsize=11.5, va="center", color="#222")
        # The verdict is a filled pill rather than a tick: a green tick reads as "good", and half of
        # these passes are the problem -- the generated data clearing a bar it should not clear.
        ax.add_patch(FancyBboxPatch((xv - 1.2, y - 0.28), 7.6, 0.56,
                                    boxstyle="round,pad=0.02,rounding_size=0.26",
                                    fc=PASS_FC if ok else FAIL_FC,
                                    ec=PASS_EC if ok else FAIL_EC, lw=1.2))
        ax.text(xv + 2.6, y, "passes" if ok else "fails", fontsize=11, fontweight="bold",
                va="center", ha="center", color=PASS_EC if ok else FAIL_EC)
        ax.text(xm, y, meaning, fontsize=11.5, va="center", color="#222")

    ax.plot([1, 99], [n - len(ROWS) + 0.45] * 2, color="#333", lw=1.1)
    ax.text(1.6, 0.25,
            "Every check that passes is a check a study would actually report. "
            "The failures only appear one axis further down.",
            fontsize=11.5, style="italic", color="#444", va="center")
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "G6_audit_scorecard.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path.name}")
    return path


if __name__ == "__main__":
    fig_scorecard()
