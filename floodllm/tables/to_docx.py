"""Export the paper result tables into a single Word document (table.docx).

Reproducible + drift-proof: every number is pulled from the SAME providers the .txt
tables use (compute_structure for the section 4.3 structural table; compute_equity to be
added for 4.4), so the .docx can never disagree with the figures. Significance stars only
-- NO concordance / verdict column (the SESOI decision-rule verdicts live in the fidelity
report, not in these descriptive tables).
"""

from __future__ import annotations

from docx import Document

from floodllm.analysis.stats_providers import compute_structure
from floodllm.paths import ROOT

OUT_PATH = ROOT / "table.docx"


def _star(p_value):
    return "***" if p_value < .001 else "**" if p_value < .01 else "*" if p_value < .05 else ""


def _beta(beta, p_value):
    if beta != beta:  # nan -> path not estimated; never render "+nan"
        return "n/a"
    return f"{beta:+.2f}{_star(p_value)}"


def _header_row(table, labels):
    for j, label in enumerate(labels):
        run = table.rows[0].cells[j].paragraphs[0].add_run(label)
        run.bold = True


def add_structure_table(doc, arm="nothink"):
    """Section 4.3: pooled full-sample structural betas, human vs AI, with per-path p."""
    stats = compute_structure(arm)
    human_n = int(stats["human_n"].iloc[0])
    ai_n = int(stats["ai_n"].iloc[0])

    doc.add_heading("Table 3. Structural path coefficients", level=2)
    cap = doc.add_paragraph()
    cap.add_run(
        f"Figure 3 model (SC, PA → TP, CP, SP → FI). Human survey (n={human_n}) "
        f"vs AI-generated household, score-only (n={ai_n}). Standardized β; "
        f"*** p<.001, ** p<.01, * p<.05."
    ).italic = True

    headers = ["#", "Path", "Human β", "AI β", "Gap"]
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    _header_row(table, headers)
    for row in stats.itertuples(index=False):
        cells = table.add_row().cells
        cells[0].text = str(row.path_num)
        cells[1].text = row.path.replace("->", " → ")
        cells[2].text = _beta(row.human_beta, row.human_p)
        cells[3].text = _beta(row.ai_beta, row.ai_p)
        cells[4].text = f"{row.gap:+.2f}"
    return table


def add_equity_tables(doc, arm="nothink"):
    """Section 4.4: within-group spread (SD ratio) + within-group per-group structure (beta+p)."""
    from floodllm.analysis.stats_providers import EQUITY_PATHS, compute_equity

    stats = compute_equity(arm)
    spread = stats[stats["section"] == "spread"]
    structure = stats[stats["section"] == "structure"]

    doc.add_heading("Table 4A. Within-group spread (SD ratio AI / human)", level=2)
    doc.add_paragraph().add_run(
        "AI-generated household, score-only. Ratio < ~0.9 indicates the AI flattens "
        "within-group household-to-household variation. 95% bootstrap CI."
    ).italic = True
    headers = ["Group", "Construct", "SD ratio", "95% CI"]
    ta = doc.add_table(rows=1, cols=len(headers))
    ta.style = "Table Grid"
    _header_row(ta, headers)
    for row in spread.itertuples(index=False):
        cells = ta.add_row().cells
        cells[0].text = row.group
        cells[1].text = row.construct_label.title()
        cells[2].text = f"{row.sd_ratio:.2f}"
        cells[3].text = f"[{row.sd_ratio_ci_low:.2f}, {row.sd_ratio_ci_high:.2f}]"

    by_group = {
        g: {r.path_key: (r.human_beta, r.human_p, r.ai_beta, r.ai_p)
            for r in structure[structure["group"] == g].itertuples(index=False)}
        for g in ["MG", "NMG"]
    }
    doc.add_heading("Table 4B. Within-group structure (standardized β, human / AI)", level=2)
    doc.add_paragraph().add_run(
        "Per-group fit of the Figure 3 model. *** p<.001, ** p<.01, * p<.05. "
        "MG n=148 is small; interpret per-group betas with caution."
    ).italic = True
    headers = ["#", "Path", "MG human", "MG AI", "NMG human", "NMG AI"]
    tb = doc.add_table(rows=1, cols=len(headers))
    tb.style = "Table Grid"
    _header_row(tb, headers)
    for key, label in EQUITY_PATHS:
        pnum = int(structure[structure["path_key"] == key]["path_num"].iloc[0])
        cells = tb.add_row().cells
        cells[0].text = str(pnum)
        cells[1].text = label
        for j, g in enumerate(["MG", "NMG"]):
            hb, hp, ab, ap = by_group[g].get(key, (float("nan"), 1, float("nan"), 1))
            cells[2 + j * 2].text = _beta(hb, hp)   # _beta renders nan as "n/a"
            cells[3 + j * 2].text = _beta(ab, ap)
    return ta, tb


SECTION_BUILDERS = {
    "structure": add_structure_table,
    "equity": add_equity_tables,
}


def build(arm="nothink", out_path=OUT_PATH, sections=None):
    sections = sections or tuple(SECTION_BUILDERS)   # default: every registered section in order
    doc = Document()
    for name in sections:
        SECTION_BUILDERS[name](doc, arm)
    doc.save(str(out_path))
    return out_path


def main(arm="nothink", out_path=None, sections=None):
    path = build(arm=arm, out_path=out_path or OUT_PATH, sections=sections)
    print(f"saved -> {path}")
    return path


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="nothink")
    ap.add_argument("--out", default=str(OUT_PATH))
    args = ap.parse_args()
    main(arm=args.arm, out_path=args.out)
