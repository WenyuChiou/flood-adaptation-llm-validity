# =============================================================
# build_findings_docx.py
# Render the multi-model findings (tables + figures + paper-style
# narrative) into a Word document: Flood_LLM_Findings.docx
#
# ⚠️ SUPERSEDED — DO NOT REGENERATE / DO NOT USE its output as a draft.
# This script hard-codes the PRE-REDESIGN narrative built on data now known
# to be WRONG: the FE coding was inverted (the "levee effect"/"experience
# paradox" and the TP~FE -0.34->+0.91 "inversion" are coding ARTIFACTS,
# RETRACTED — corrected FE->TP is +0.30, positive in both groups), the
# "no equity blind spot" framing is moot, and the item set was unpurified.
# The authoritative scope + corrected results live in ../analysis/
# (PIVOT_ANALYSIS.md, SCOPE_VALIDATION.md, sem_paths_survey.csv). Kept only
# for provenance. The new manuscript is written fresh from analysis/.
# =============================================================

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root on sys.path (config / run_elicitation live there)
import os
import pandas as pd
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

OUT = "outputs"
NAVY = RGBColor(0x1F, 0x3A, 0x5F)
GREY = RGBColor(0x55, 0x55, 0x55)
HEADER_FILL = "1F3A5F"
ALT_FILL = "EAF2F8"
CONTENT_W = Inches(6.5)


# ── styling helpers ──────────────────────────────────────────
def shade(cell, fill):
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear")
    sh.set(qn("w:fill"), fill)
    cell._tc.get_or_add_tcPr().append(sh)


def set_cell(cell, text, *, bold=False, white=False, size=9, align="left"):
    cell.text = ""
    p = cell.paragraphs[0]
    p.alignment = {"left": WD_ALIGN_PARAGRAPH.LEFT, "center": WD_ALIGN_PARAGRAPH.CENTER,
                   "right": WD_ALIGN_PARAGRAPH.RIGHT}[align]
    r = p.add_run(str(text))
    r.bold = bold
    r.font.size = Pt(size)
    if white:
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)


def _set_borders(table):
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), "single")
        e.set(qn("w:sz"), "4")
        e.set(qn("w:color"), "BFC9D4")
        borders.append(e)
    table._tbl.tblPr.append(borders)


def add_table(doc, headers, rows, widths, aligns=None, fontsize=9, caption=None):
    if caption:
        cap = doc.add_paragraph()
        cr = cap.add_run(caption)
        cr.bold = True
        cr.font.size = Pt(9)
        cr.font.color.rgb = NAVY
    t = doc.add_table(rows=1, cols=len(headers))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    aligns = aligns or ["left"] * len(headers)
    for j, h in enumerate(headers):
        c = t.rows[0].cells[j]
        set_cell(c, h, bold=True, white=True, size=fontsize, align="center")
        shade(c, HEADER_FILL)
    for i, row in enumerate(rows):
        cells = t.add_row().cells
        for j, val in enumerate(row):
            set_cell(cells[j], val, size=fontsize, align=aligns[j])
            if i % 2 == 1:
                shade(cells[j], ALT_FILL)
    for j, w in enumerate(widths):
        for r in t.rows:
            r.cells[j].width = w
    _set_borders(t)
    doc.add_paragraph()
    return t


def _caption(doc, text):
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cr = cap.add_run(text)
    cr.italic = True
    cr.font.size = Pt(9)
    cr.font.color.rgb = GREY


def add_figure(doc, path, width, caption):
    if not os.path.exists(path):
        doc.add_paragraph(f"[missing figure: {path}]")
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(path, width=width)
    _caption(doc, caption)
    doc.add_paragraph()


def add_figure_pair(doc, left, right, width_each, caption):
    tt = doc.add_table(rows=1, cols=2)
    tt.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, fig in enumerate((left, right)):
        cell = tt.rows[0].cells[j]
        cell.width = Inches(3.1)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        if os.path.exists(fig):
            p.add_run().add_picture(fig, width=width_each)
        else:
            p.add_run(f"[missing {fig}]")
    _caption(doc, caption)
    doc.add_paragraph()


def body(doc, text, *, space=8):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(space)
    # bold spans delimited by **
    for k, seg in enumerate(text.split("**")):
        r = p.add_run(seg)
        r.bold = (k % 2 == 1)
    return p


def bullets(doc, items):
    for it in items:
        p = doc.add_paragraph(style="List Bullet")
        for k, seg in enumerate(it.split("**")):
            r = p.add_run(seg)
            r.bold = (k % 2 == 1)


def ref(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.5)
    p.paragraph_format.first_line_indent = Inches(-0.5)
    p.paragraph_format.space_after = Pt(6)
    r = p.add_run(text)
    r.font.size = Pt(10)


# ── data ─────────────────────────────────────────────────────
def metrics(label):
    plac = pd.read_csv(f"{OUT}/plac_{label}.csv")
    gda = pd.read_csv(f"{OUT}/gda_{label}.csv")
    ebs = pd.read_csv(f"{OUT}/ebs_{label}.csv")
    bas = pd.read_csv(f"{OUT}/bas_{label}.csv").set_index("scope")
    return {
        "PLAC": plac["PLAC"].mean(skipna=True),
        "GDA": gda["GDA"].mean(skipna=True),
        "GDA_n": int(gda["GDA"].sum(skipna=True)),
        "EBS": 100 * ebs["blind_spot"].mean(skipna=True),
        "BAS_full": bas.loc["full", "BAS_pearson_r"],
        "BAS_MG": bas.loc["MG", "BAS_pearson_r"],
        "BAS_NMG": bas.loc["NMG", "BAS_pearson_r"],
    }


def betas(label):
    d = pd.read_csv(f"{OUT}/sem_paths_{label}.csv")
    return d[(d.kind == "structural") & (d.group == "POOLED")].set_index("path")


def main():
    cross = pd.read_csv(f"{OUT}/cross_model_summary.csv").set_index("model")
    so_m, ge_m = metrics("claude-sonnet-4-6"), metrics("gemma3-4b")
    sv_b, so_b = betas("survey"), betas("claude-sonnet-4-6")
    fe = pd.read_csv(f"{OUT}/fe_paradox_traces.csv")

    doc = Document()
    st = doc.styles["Normal"]
    st.font.name = "Calibri"
    st.font.size = Pt(11)
    for sec in doc.sections:
        sec.page_width, sec.page_height = Inches(8.5), Inches(11)
        sec.top_margin = sec.bottom_margin = Inches(1)
        sec.left_margin = sec.right_margin = Inches(1)
    for hs, sz in (("Heading 1", 16), ("Heading 2", 13)):
        s = doc.styles[hs]
        s.font.name = "Calibri"
        s.font.size = Pt(sz)
        s.font.color.rgb = NAVY
        s.font.bold = True

    # ── Title ──
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    tr = title.add_run("Can LLM Agents Reproduce an Empirical Flood-Adaptation SEM?")
    tr.bold = True
    tr.font.size = Pt(19)
    tr.font.color.rgb = NAVY
    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sr = sub.add_run("A multi-model behavioral elicitation study — Passaic River "
                     "Basin household survey (n = 937; MG = 148, NMG = 789)")
    sr.italic = True
    sr.font.size = Pt(11)
    sr.font.color.rgb = GREY
    doc.add_paragraph()

    # ── Abstract ──
    doc.add_heading("Abstract", level=1)
    body(doc, "Large language models (LLMs) are increasingly proposed as synthetic "
              "survey respondents, yet it is unclear whether agents prompted to "
              "role-play individual households can reproduce the latent behavioral "
              "structure that a structural equation model (SEM) recovers from real "
              "respondents. We address this question directly. Drawing on a flood-"
              "adaptation survey of 937 households in the Passaic River Basin, we "
              "construct synthetic personas, have three LLMs answer the same "
              "instrument, fit the same thirteen-path model (H1–H13) to the "
              "synthetic and empirical responses, and compare the two sets of "
              "standardized coefficients with four alignment metrics. We find that all "
              "three models — spanning two families and three capability tiers — "
              "systematically underestimate the between-household variance of the "
              "flood risk-appraisal constructs (threat, coping, and stakeholder "
              "perception) while reproducing the social-context constructs (social "
              "capital and place attachment) faithfully. This compression is "
              "consequential: in the smallest model it is severe enough to render the "
              "appraisal pathways statistically inestimable, whereas the largest model "
              "(Claude Sonnet 4.6) yields a fully estimable SEM that reproduces the "
              "direction of marginalized-versus-non-marginalized group differences on "
              "eleven of thirteen paths. The only systematic misalignment concerns the "
              "flood-experience pathways, where the model inverts the empirically "
              "documented “levee effect” — a divergence its own reasoning "
              "traces explain.")

    # ── Introduction ──
    doc.add_heading("1. Introduction", level=1)
    body(doc, "Survey-calibrated agent simulation promises to extend scarce behavioral "
              "data, but its validity for latent psychological constructs is largely "
              "untested. A demanding test is whether synthetic respondents reproduce "
              "not merely marginal response distributions but the covariance structure "
              "that an SEM estimates — the directed relationships among latent factors "
              "that constitute a behavioral theory. We use a flood-adaptation SEM as "
              "ground truth because its constructs span a useful range, from concrete "
              "social context (which an agent can read off its persona) to abstract "
              "risk appraisal (which it must infer), and because it is estimated on "
              "two policy-relevant subgroups: a marginalized group (MG) and a non-"
              "marginalized group (NMG). We evaluate three models — a local 4-billion-"
              "parameter open model (gemma3:4b) and two API models (claude-haiku-4-5 "
              "and claude-sonnet-4-6) — and ask three questions: do the agents "
              "reproduce the empirical variance, can their data even be fit, and do "
              "their estimated pathways align with the human pathways?")

    # ── Methods ──
    doc.add_heading("2. Methods", level=1)
    body(doc, "For each group we bootstrapped 150 synthetic households from the "
              "empirical joint distribution of socio-demographic and housing "
              "attributes and rendered each as a plain-language persona; group labels "
              "and any construct scores were withheld so that the agent inferred its "
              "attitudes from lived-experience details alone. Each agent rated the "
              "verbatim survey items (five-point Likert) for six constructs and five "
              "adaptation actions, returning structured JSON; a 10% random subsample of "
              "calls additionally returned free-text justifications (“reason "
              "traces”). A single hypothesis list defined both the SEM and the "
              "metric vector (K = 13 structural paths): the group indicator predicts "
              "social capital, place attachment, and flood experience (H1–H3); those "
              "in turn predict threat, coping, and stakeholder perception (H4–H10); "
              "and the three appraisal constructs predict flood-insurance intention "
              "(H11–H13). We fit the model on the pooled sample and on each group, and "
              "compared LLM and survey coefficients with the four metrics defined in "
              "Section 3.4.")

    # ── Results ──
    doc.add_heading("3. Results", level=1)

    # 3.1 cross-model
    doc.add_heading("3.1 Cross-model overview", level=2)
    body(doc, "Table 1 and Figure 1 summarize every model along the three axes of "
              "interest: how faithfully it reproduces between-household variance on the "
              "three risk-appraisal constructs, whether the resulting SEM can be "
              "estimated at all, and how strongly its path coefficients correlate with "
              "the empirical ones. A clear ordering emerges. The variance of social "
              "capital and place attachment (not shown in the table, but near or above "
              "the empirical values in Figure 2) is reproduced by every model, because "
              "these constructs are anchored in concrete persona facts. The variance of "
              "threat (TP), coping (CP), and stakeholder perception (SP) is compressed "
              "to roughly half the empirical value by all three models, and only Claude "
              "Sonnet 4.6 produces an SEM in which all thirteen paths are estimable.")

    def cv(model, col):
        v = cross.loc[model, col]
        return "" if pd.isna(v) else (f"{v:.2f}" if isinstance(v, float) else str(v))

    rows = [[m.replace(" (ground truth)", ""), cv(m, "n"),
             cv(m, "SD_TP"), cv(m, "SD_CP"), cv(m, "SD_SP"),
             cross.loc[m, "SEM_estimable"], cv(m, "GDA_mean"),
             cv(m, "BAS_full"), str(cross.loc[m, "cost"])]
            for m in ["survey (ground truth)", "gemma3:4b", "claude-haiku-4-5",
                      "claude-sonnet-4-6"]]
    add_table(doc, ["Model", "n", "SD\nTP", "SD\nCP", "SD\nSP", "SEM estimable",
                    "GDA", "BAS", "Cost"], rows,
              widths=[Inches(1.45), Inches(0.45), Inches(0.5), Inches(0.5),
                      Inches(0.5), Inches(1.25), Inches(0.55), Inches(0.55),
                      Inches(0.75)],
              aligns=["left", "center", "center", "center", "center", "center",
                      "center", "center", "center"],
              caption="Table 1. Cross-model comparison. SD columns are the between-"
                      "household composite standard deviation of each appraisal "
                      "construct (empirical reference: TP 0.74, CP 0.63, SP 0.90). "
                      "GDA and BAS are defined in Section 3.4.")
    add_figure(doc, f"{OUT}/fig_cross_model_summary.png", CONTENT_W,
               "Figure 1. Full cross-model scorecard. Each row is a model; the survey "
               "row is the empirical reference. Columns report appraisal-construct "
               "variance, zero-variance items, SEM estimability, and all four "
               "alignment metrics. The figure makes visible that capability improves "
               "estimability and alignment but does not restore appraisal variance.")

    # 3.2 variance
    doc.add_heading("3.2 The appraisal constructs are variance-compressed in every "
                    "model", level=2)
    body(doc, "Figure 2 is the central empirical result. The bars give the standard "
              "deviation, across households, of each construct’s mean item score "
              "— the quantity an SEM needs in order to estimate relationships among "
              "factors. For social capital and place attachment the LLM bars match or "
              "exceed the survey bar: agents differentiate households on these "
              "constructs because the relevant information (a neighborhood description, "
              "years of residence) is stated explicitly in the persona. For threat, "
              "coping, and stakeholder perception every model collapses to roughly "
              "0.2–0.4 against the survey’s 0.6–0.9. The effect holds across two "
              "model families and with sampling temperature set to 0.7, so it is not "
              "an artifact of a single model or of deterministic decoding. "
              "Substantively, the agents converge on a similar level of perceived "
              "flood risk regardless of the household they are simulating, flattening "
              "exactly the inter-individual differences that the survey instrument was "
              "designed to capture.")
    add_figure(doc, f"{OUT}/fig_variance_compression.png", Inches(6.0),
               "Figure 2. Between-household composite standard deviation by construct, "
               "survey (blue) versus three LLMs. Social-context constructs (SC, PA) are "
               "reproduced; risk-appraisal constructs (TP, CP, SP) are compressed to "
               "about half the empirical spread in all models.")

    # 3.3 estimability
    doc.add_heading("3.3 Compression severity determines whether the SEM can be "
                    "estimated", level=2)
    body(doc, "Variance compression is not merely a fidelity problem; past a "
              "threshold it makes estimation impossible. When an item becomes constant "
              "across respondents — as occurred for gemma3:4b, which gave an identical "
              "rating to all 297 profiles on one threat item — the indicator "
              "covariance matrix is singular and the latent regressions that depend on "
              "it cannot be identified. In the gemma3:4b fit, seven of the ten latent-"
              "on-latent paths (H4–H10) collapsed to exactly zero with undefined "
              "standard errors, so those coefficients are uninterpretable rather than "
              "simply small. Sonnet 4.6 compressed the same constructs but left every "
              "item non-degenerate, yielding a clean multi-group solution with all "
              "thirteen paths estimable (n = 150 per group). The practical criterion "
              "for using LLM agents in SEM-based work is therefore not whether their "
              "variance matches humans, but whether it remains non-zero and "
              "well-conditioned — a criterion the small model fails and the large "
              "model meets.")

    # 3.4 alignment + metric definitions + both models
    doc.add_heading("3.4 Behavioral alignment", level=2)
    body(doc, "We quantify how closely each LLM-derived SEM matches the empirical SEM "
              "with four metrics, each operating on the thirteen standardized "
              "structural coefficients. The **Path-Level Alignment Coefficient "
              "(PLAC)** scores each path as the product of a same-sign indicator and "
              "the ratio of the smaller to the larger absolute coefficient; it ranges "
              "from 0 (the coefficients disagree in sign, regardless of magnitude) to "
              "1 (identical sign and magnitude), so its mean summarizes path-by-path "
              "fidelity. The **Group-Differentiation Alignment (GDA)** asks, for each "
              "path, whether the model reproduces the sign of the marginalized-versus-"
              "non-marginalized coefficient difference seen in the survey; its mean is "
              "the fraction of group-difference directions recovered, and it speaks "
              "directly to whether a model captures how vulnerable and non-vulnerable "
              "households differ. The **Equity Blind Spot Score (EBS)** is the "
              "percentage of paths on which the model’s marginalized-group "
              "coefficient sits closer to the survey’s non-marginalized "
              "coefficient than to the survey’s marginalized one; values above "
              "50% would indicate that the model assigns non-marginalized behavioral "
              "logic to structurally constrained agents, and we test the difference "
              "with a one-sample Wilcoxon signed-rank test. The **Behavioral Alignment "
              "Score (BAS)** is the Pearson correlation between the full LLM and survey "
              "coefficient vectors, reported for the full sample and for each group; it "
              "ranges from −1 (systematic inversion) through 0 (incoherent) to 1 "
              "(strong structural agreement).")
    body(doc, "Table 2 reports all four metrics for both fitted models. We include "
              "gemma3:4b alongside Sonnet 4.6 to show the cost of degeneracy: because "
              "seven of its appraisal paths are pinned at zero, gemma3:4b’s PLAC "
              "and GDA are mechanically deflated — the low values reflect inestimable "
              "coefficients, not genuine sign reversals — so its metrics are "
              "interpretable only on the handful of paths it can identify (the group "
              "effects H1–H3 and the insurance effects H11–H13). Sonnet 4.6, by "
              "contrast, supports a substantive reading across all thirteen paths.")
    add_table(doc, ["Metric (range)", "Sonnet 4.6", "gemma3:4b", "What the value means"],
              [["PLAC (0–1)", f"{so_m['PLAC']:.2f}", f"{ge_m['PLAC']:.2f}",
                "Mean path-level sign+magnitude fidelity; Sonnet aligns strongly on "
                "appraisal antecedents, gemma is deflated by its zero paths"],
               ["GDA (0–1)",
                f"{so_m['GDA']:.2f} ({so_m['GDA_n']}/13)",
                f"{ge_m['GDA']:.2f} ({ge_m['GDA_n']}/13)",
                "Fraction of group-difference directions reproduced; Sonnet recovers "
                "11/13, gemma only the non-degenerate paths"],
               ["EBS (0–100%)", f"{so_m['EBS']:.1f}%", f"{ge_m['EBS']:.1f}%",
                "Share of paths where LLM-MG is closer to survey-NMG; both below 50% "
                "(no systematic equity blind spot; Wilcoxon n.s.)"],
               ["BAS full / MG / NMG (−1–1)",
                f"{so_m['BAS_full']:.2f} / {so_m['BAS_MG']:.2f} / {so_m['BAS_NMG']:.2f}",
                f"{ge_m['BAS_full']:.2f} / {ge_m['BAS_MG']:.2f} / {ge_m['BAS_NMG']:.2f}",
                "Vector correlation of coefficients; positive for both, strongest for "
                "Sonnet on the full and NMG vectors"]],
              widths=[Inches(1.5), Inches(1.15), Inches(1.05), Inches(2.8)],
              aligns=["left", "center", "center", "left"], fontsize=9,
              caption="Table 2. Section 3.4 alignment metrics for the two fitted "
                      "models. gemma3:4b values are confounded by its degenerate "
                      "appraisal paths and are shown for comparison only.")

    body(doc, "Figures 3–5 give the path-by-path detail, with Sonnet 4.6 on the left "
              "of each pair and gemma3:4b on the right. The PLAC map (Figure 3) shows "
              "that Sonnet’s alignment is genuine and concentrated on the "
              "threat-perception antecedents — the path from place attachment to "
              "threat perception is nearly perfect, and the path from social capital "
              "to threat perception is strong — whereas gemma3:4b is uniformly dark "
              "because its appraisal coefficients are zero rather than merely "
              "misaligned. The GDA map (Figure 4) tells the clearest story: Sonnet "
              "reproduces the marginalized-versus-non-marginalized difference on all "
              "but two paths, while gemma3:4b can only express a group difference on "
              "the paths it estimates, so most of its column is uninformative. The EBS "
              "scatter (Figure 5) plots each LLM-MG coefficient against the survey-MG "
              "(circles) and survey-NMG (triangles) values; points near the 45° line "
              "indicate that the simulated marginalized household behaves like the real "
              "marginalized household. For Sonnet the MG points cluster around the "
              "diagonal and the blind-spot share stays below half, confirming the "
              "absence of a systematic equity blind spot.")
    add_figure_pair(doc, f"{OUT}/fig3_plac_claude-sonnet-4-6.png",
                    f"{OUT}/fig3_plac_gemma3-4b.png", Inches(2.6),
                    "Figure 3. PLAC heat maps: Sonnet 4.6 (left) and gemma3:4b "
                    "(right). Green = aligned, red = misaligned/zero. Sonnet aligns on "
                    "the appraisal antecedents; gemma is uniformly low because H4–H10 "
                    "are degenerate.")
    add_figure_pair(doc, f"{OUT}/fig4_gda_claude-sonnet-4-6.png",
                    f"{OUT}/fig4_gda_gemma3-4b.png", Inches(2.6),
                    "Figure 4. GDA heat maps: Sonnet 4.6 (left) reproduces 11/13 "
                    "group-difference directions; gemma3:4b (right) can express a "
                    "direction only on its non-degenerate paths.")
    add_figure_pair(doc, f"{OUT}/fig5_ebs_claude-sonnet-4-6.png",
                    f"{OUT}/fig5_ebs_gemma3-4b.png", Inches(3.0),
                    "Figure 5. Equity-blind-spot scatter: LLM-MG coefficient (vertical) "
                    "versus survey-MG (circles) and survey-NMG (triangles). Proximity "
                    "to the 45° line indicates the simulated marginalized household "
                    "matches the empirical one. Sonnet 4.6 (left), gemma3:4b (right).")

    # 3.5 FE paradox
    doc.add_heading("3.5 The flood-experience paradox", level=2)
    body(doc, "Both alignment maps fail in the same place — the paths from flood "
              "experience to the appraisal constructs — and the failure is "
              "substantive rather than statistical. In the empirical model these paths "
              "are negative (Table 3): households that have already flooded report "
              "lower, not higher, threat and coping perception. This counterintuitive "
              "sign is the well-documented “levee effect” or risk-perception "
              "paradox, in which direct experience and a sense of past survival dampen "
              "perceived future threat (Tobin 1995; Wachinger et al. 2013; "
              "Di Baldassarre et al. 2013). Sonnet 4.6 instead applies the "
              "common-sense causal direction, making threat perception increase "
              "sharply with experience (β = +0.91 against the survey’s "
              "−0.34). Table 4 shows that the model’s own reasoning produces "
              "this inversion: agents that “remember” flooding cite it as a "
              "reason for high concern, while agents that have not flooded cite the "
              "absence of experience as a reason for low concern and limited coping "
              "knowledge. The reasoning is coherent and well grounded in each persona, "
              "yet it encodes a folk-causal model — experience breeds vigilance — that "
              "contradicts the empirical behavioral pattern, and it is the single locus "
              "of misalignment in an otherwise well-aligned model.")

    def b(path, bdf):
        return f"{bdf.loc[path,'est_std']:+.2f}" if path in bdf.index else "—"
    add_table(doc, ["Path", "Survey β", "Sonnet β", "Reading"],
              [["TP ~ FE", b("TP~FE", sv_b), b("TP~FE", so_b),
                "Sign reversal — the strongest single divergence"],
               ["CP ~ FE", b("CP~FE", sv_b), b("CP~FE", so_b), "Sign reversal"],
               ["SP ~ FE", b("SP~FE", sv_b), b("SP~FE", so_b),
                "Same (negative) sign; group-difference direction differs"]],
              widths=[Inches(1.1), Inches(1.0), Inches(1.0), Inches(3.4)],
              aligns=["left", "center", "center", "left"],
              caption="Table 3. Flood-experience path coefficients (pooled, "
                      "standardized): empirical values are negative — the experience "
                      "paradox — whereas Sonnet makes the threat and coping paths "
                      "positive.")
    fe_rows = []
    for _, r in fe.iterrows():
        reason = str(r["reason"])
        if len(reason) > 150:
            reason = reason[:148] + "…"
        item = f"{r['construct']}-{str(r['item']).split('_')[-1].replace('Q', '')}"
        fe_rows.append([r["flood_experienced"], r["group"], item,
                        str(r["rating"]), reason])
    add_table(doc, ["Exp.", "Group", "Item", "Rating",
                    "Verbatim agent reasoning (excerpt)"], fe_rows,
              widths=[Inches(0.5), Inches(0.6), Inches(0.6), Inches(0.55),
                      Inches(4.25)],
              aligns=["center", "center", "center", "center", "left"], fontsize=8,
              caption="Table 4. Curated reason traces. Experienced agents reason "
                      "toward high threat perception and inexperienced agents toward "
                      "low — the mechanism that produces TP~FE = +0.91.")

    # ── Discussion ──
    doc.add_heading("4. Discussion", level=1)
    body(doc, "Three conclusions follow. First, current LLMs are not drop-in survey "
              "respondents for latent risk-appraisal constructs: they compress the "
              "between-respondent variance of subjective perception items and thereby "
              "attenuate the very relationships an SEM is meant to estimate, even as "
              "they faithfully reproduce constructs tied to concrete, stated "
              "attributes. Second, model capability buys usability more than fidelity. "
              "The larger model did not restore human-level appraisal variance, but it "
              "avoided the degenerate, inestimable fit that the small model produced — "
              "and estimability is a precondition for any structural comparison, so the "
              "capability gap matters even where the variance gap does not close. "
              "Third, group differentiation is a relative strength: the best model "
              "reproduced the direction of marginalized-versus-non-marginalized "
              "differences on eleven of thirteen paths and showed no systematic equity "
              "blind spot, suggesting that LLM agents may be more trustworthy for "
              "comparative, between-group questions than for recovering absolute "
              "structural magnitudes. Finally, the framework localizes and explains "
              "divergence rather than merely scoring it: the reason traces convert an "
              "anomalous coefficient into an interpretable mechanism — the model’s "
              "experience-breeds-vigilance heuristic — which is itself a finding about "
              "where simulated and human risk cognition part ways (Wachinger et al. "
              "2013; Bubeck et al. 2012).")

    # ── Limitations ──
    doc.add_heading("5. Limitations", level=1)
    body(doc, "Each profile was elicited once in ratings-only mode; brief and full-"
              "reasoning elicitation gave near-identical variance, so this is an "
              "efficiency rather than a fidelity choice, but multi-sample averaging "
              "was not explored. Diagnostic LLM runs used 30 profiles per group and "
              "are indicative, whereas the Sonnet results use 150 per group. One "
              "mislabeled local model package (gemma4:e4b) returned empty completions "
              "for all structured prompts and was unusable, a reminder to validate raw "
              "model output before a study run. Costs were modest — about $6.56 for "
              "the full Sonnet run of 300 observations. Whether a redesigned "
              "instrument with more behaviorally grounded appraisal items, or higher-"
              "temperature and multi-sample elicitation, can widen the compressed "
              "appraisal variance toward human levels remains an open question.")

    # ── References ──
    doc.add_heading("References", level=1)
    body(doc, "Selected literature on the levee effect and the risk-perception "
              "paradox (starting stub).", space=6)
    for r in [
        "Bubeck, P., Botzen, W. J. W., & Aerts, J. C. J. H. (2012). A review of risk "
        "perceptions and other factors that influence flood mitigation behavior. "
        "Risk Analysis, 32(9), 1481–1495.",
        "Burningham, K., Fielding, J., & Thrush, D. (2008). ‘It’ll never "
        "happen to me’: understanding public awareness of local flood risk. "
        "Disasters, 32(2), 216–238.",
        "Di Baldassarre, G., Viglione, A., Carr, G., Kuil, L., Salinas, J. L., & "
        "Blöschl, G. (2013). Socio-hydrology: conceptualising human-flood "
        "interactions. Hydrology and Earth System Sciences, 17(8), 3295–3303.",
        "Grothmann, T., & Reusswig, F. (2006). People at risk of flooding: why some "
        "residents take precautionary action while others do not. Natural Hazards, "
        "38(1), 101–120.",
        "Tobin, G. A. (1995). The levee love affair: a stormy relationship? Water "
        "Resources Bulletin, 31(3), 359–367.",
        "Wachinger, G., Renn, O., Begg, C., & Kuhlicke, C. (2013). The risk perception "
        "paradox—implications for governance and communication of natural "
        "hazards. Risk Analysis, 33(6), 1049–1065.",
    ]:
        ref(doc, r)

    path = "Flood_LLM_Findings.docx"
    doc.save(path)
    print("saved ->", path)


if __name__ == "__main__":
    main()
