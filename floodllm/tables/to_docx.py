"""Export the paper result tables into a single Word document (table.docx).

Reproducible + drift-proof: every number is pulled from the SAME providers the .txt
tables use (compute_structure for the section 4.3 structural table; compute_equity to be
added for 4.4), so the .docx can never disagree with the figures. Significance stars only
-- NO concordance / verdict column (the SESOI decision-rule verdicts live in the fidelity
report, not in these descriptive tables).
"""

from __future__ import annotations

from pathlib import Path

from docx import Document

from floodllm.analysis.stats_providers import STRUCT_BOOT_N, compute_structure
from floodllm.paths import ROOT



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


_MODEL_LABEL = {
    "figure3": "No-FE baseline model (SC, PA → TP, CP, SP → FI)",
    "fe": "FE-augmented model (SC, PA, FE → TP, CP, SP → FI)",
}


def _beta_ci(beta, p_value, lo, hi):
    if beta != beta:
        return "n/a"
    if lo != lo or hi != hi:   # nan CI bounds = <20 successful bootstrap resamples
        return f"{_beta(beta, p_value)} [CI n/a]"
    return f"{_beta(beta, p_value)} [{lo:+.2f}, {hi:+.2f}]"


def add_structure_table(doc, arm="nothink", model="figure3"):
    """Section 4.3: pooled full-sample structural betas, human vs AI, with p + 95% CI."""
    stats = compute_structure(arm, model, n_boot=STRUCT_BOOT_N)
    human_n = int(stats["human_n"].iloc[0])
    ai_n = int(stats["ai_n"].iloc[0])

    doc.add_heading("Table 3. Structural path coefficients", level=2)
    cap = doc.add_paragraph()
    cap.add_run(
        f"{_MODEL_LABEL.get(model, model)}. Human survey (n={human_n}) "
        f"vs AI-generated household, score-only (n={ai_n}). Standardized β with "
        f"{STRUCT_BOOT_N}-resample bootstrap 95% CI; *** p<.001, ** p<.01, * p<.05."
    ).italic = True

    headers = ["#", "Path", "Human β [95% CI]", "AI β [95% CI]", "Gap"]
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    _header_row(table, headers)
    for row in stats.itertuples(index=False):
        cells = table.add_row().cells
        cells[0].text = f"P{row.path_num}"
        cells[1].text = row.path.replace("->", " → ")
        cells[2].text = _beta_ci(row.human_beta, row.human_p, row.human_lo, row.human_hi)
        cells[3].text = _beta_ci(row.ai_beta, row.ai_p, row.ai_lo, row.ai_hi)
        cells[4].text = f"{row.gap:+.2f}"
    return table


def add_equity_tables(doc, arm="nothink", model="figure3"):
    """Section 4.4: within-group spread (SD ratio) + within-group per-group structure (beta+p)."""
    from floodllm.analysis.stats_providers import compute_equity

    stats = compute_equity(arm, model)
    spread = stats[stats["section"] == "spread"]
    structure = stats[stats["section"] == "structure"]
    # model-agnostic path list (9 for figure3, 12 for fe), ordered by P-number
    ordered_paths = (structure[["path_key", "path_label", "path_num"]]
                     .drop_duplicates().sort_values("path_num"))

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
        f"Per-group fit of the {_MODEL_LABEL.get(model, model)}. *** p<.001, ** p<.01, * p<.05. "
        "MG n=148 is small; interpret per-group betas with caution."
    ).italic = True
    headers = ["#", "Path", "MG human", "MG AI", "NMG human", "NMG AI"]
    tb = doc.add_table(rows=1, cols=len(headers))
    tb.style = "Table Grid"
    _header_row(tb, headers)
    for prow in ordered_paths.itertuples(index=False):
        key, label, pnum = prow.path_key, prow.path_label, int(prow.path_num)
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


def build(arm="nothink", out_path=None, sections=None, model="figure3"):
    sections = sections or tuple(SECTION_BUILDERS)   # default: every registered section in order
    if out_path is None:
        out_path = ROOT / "outputs" / model / "table.docx"   # symmetric: outputs/figure3 | outputs/fe
    out_path = Path(out_path)   # accept str from the --out CLI arg / legacy callers
    doc = Document()
    for name in sections:
        SECTION_BUILDERS[name](doc, arm, model)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    return out_path


def main(arm="nothink", out_path=None, sections=None, model="figure3"):
    path = build(arm=arm, out_path=out_path, sections=sections, model=model)
    print(f"saved -> {path}")
    return path


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="nothink")
    ap.add_argument("--model", default="figure3")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    main(arm=args.arm, out_path=args.out, model=args.model)
