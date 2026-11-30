#!/usr/bin/env python3
"""Catalog submission artifacts and saved settings without exporting household data.

This command uses only the Python standard library. It creates a NEW directory;
it never generates model responses, fits a model, or overwrites research inputs.
Metadata completeness is separate from successful statistical reproduction.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess
import xml.etree.ElementTree as ET
from zipfile import ZipFile

NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
MODEL_FIELDS = {
    "model", "model_digest", "backend", "backend_version", "temperature",
    "num_predict", "max_tokens", "thinking", "top_p", "top_k",
    "top_p_top_k_note",
}
PROTOCOL_FIELDS = {
    "prompt_variant", "item_set", "item_text_source", "item_text_sha256",
    "n_items_per_construct", "adaptation_items", "adaptation_routing", "prompt_sha256",
}
COVERAGE_FIELDS = {
    "n_profiles_planned", "n_profiles_completed", "n_profiles_resumed",
    "calls_planned", "calls_planned_this_session", "calls_made",
    "n_parse_failures", "n_prompts_exhausted", "transient_call_failures",
}
PACKAGE_FIELDS = {"numpy", "pandas", "scipy", "semopy", "statsmodels", "R", "lavaan"}
CONSTRUCT_KEYS = {"SC", "PA", "FE", "TP", "CP", "SP"}
ADAPTATION_KEYS = {
    "do_nothing", "insurance", "elevation", "elevation_plus_insurance", "relocation",
    "FI", "HE", "BP", "RL",
}
HEX_SHA256 = re.compile(r"^[0-9a-fA-F]{64}$")
SECRET = re.compile(
    r"(?:"
    r"sk-ant-[A-Za-z0-9_-]{20,}|"
    r"sk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{32,}|"
    r"(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{30,})|"
    r"(?:AKIA|ASIA)[A-Z0-9]{16}|"
    r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----|"
    r"https?://[^/\s:@]+:[^/\s@]+@"
    r")"
)
SCALAR = (str, int, float, bool, type(None))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _text(element: ET.Element) -> str:
    if element.tag in {f"{{{NS['w']}}}del", f"{{{NS['w']}}}moveFrom"}:
        return ""
    if element.tag == f"{{{NS['w']}}}t":
        return element.text or ""
    return "".join(_text(child) for child in element)


def document_catalog(path: Path) -> dict:
    with ZipFile(path) as archive:
        document = ET.fromstring(archive.read("word/document.xml"))
        body = document.find("w:body", NS)
        if body is None:
            raise ValueError("Missing Word document body")
        captions = []
        for paragraph in body.findall("w:p", NS):
            text = _text(paragraph).strip()
            match = re.match(r"^(Fig(?:ure)?\.?\s*\d+|Table\s+S?\d+|Text\s+S\d+)\.\s*(.+)", text)
            if match:
                captions.append({"label": match[1], "caption": match[2]})
        media = sorted(
            hashlib.sha256(archive.read(name)).hexdigest()
            for name in archive.namelist() if name.startswith("word/media/")
        )
    return {"sha256": sha256(path), "captions": captions, "embedded_media_sha256": media}


def _selected_mapping(record: dict, key: str) -> dict:
    value = record.get(key, {})
    if not isinstance(value, dict):
        raise ValueError("Unexpected metadata structure; export refused")
    return value


def _validate_protocol(protocol: dict) -> None:
    scalar_fields = PROTOCOL_FIELDS - {"n_items_per_construct", "adaptation_items", "prompt_sha256"}
    if any(not isinstance(protocol[key], SCALAR) for key in scalar_fields if key in protocol):
        raise ValueError("Unexpected structured value in protocol metadata; export refused")
    item_text_hash = protocol.get("item_text_sha256")
    if item_text_hash is not None and (not isinstance(item_text_hash, str) or not HEX_SHA256.fullmatch(item_text_hash)):
        raise ValueError("Invalid protocol hash metadata; export refused")
    if "n_items_per_construct" in protocol:
        counts = protocol["n_items_per_construct"]
        if (not isinstance(counts, dict) or
                any(key not in CONSTRUCT_KEYS or not isinstance(value, int) or isinstance(value, bool) or value < 0
                    for key, value in counts.items())):
            raise ValueError("Invalid construct item-count metadata; export refused")
    if "prompt_sha256" in protocol:
        hashes = protocol["prompt_sha256"]
        if (not isinstance(hashes, dict) or
                any(not isinstance(key, str) or not key or not isinstance(value, str) or
                    not HEX_SHA256.fullmatch(value) for key, value in hashes.items())):
            raise ValueError("Invalid prompt hash metadata; export refused")
    if "adaptation_items" in protocol:
        items = protocol["adaptation_items"]
        if (not isinstance(items, list) or
                any(not isinstance(item, str) or item not in ADAPTATION_KEYS for item in items)):
            raise ValueError("Unknown adaptation item metadata; export refused")


def sanitize_run(record: dict) -> dict:
    """Whitelist settings and counts; omit hosts, profiles, responses and patches."""
    if not isinstance(record, dict):
        raise ValueError("Unexpected metadata structure; export refused")
    identity = _selected_mapping(record, "identity")
    model = _selected_mapping(record, "model")
    protocol = _selected_mapping(record, "protocol")
    coverage = _selected_mapping(record, "coverage")
    environment = _selected_mapping(record, "environment")
    integrity = _selected_mapping(record, "integrity")
    package_versions = environment.get("package_versions", {})
    if not isinstance(package_versions, dict):
        raise ValueError("Unexpected package-version structure; export refused")
    safe = {
        "identity": {k: identity[k] for k in ("arm", "run_id", "git_commit", "git_dirty") if k in identity},
        "model": {k: v for k, v in model.items() if k in MODEL_FIELDS},
        "protocol": {k: v for k, v in protocol.items() if k in PROTOCOL_FIELDS},
        "coverage": {k: v for k, v in coverage.items() if k in COVERAGE_FIELDS},
        "environment": {k: environment[k] for k in ("os", "gpu", "python_version", "ollama_version") if k in environment},
        "integrity": {k: integrity[k] for k in ("passed", "run_complete") if k in integrity},
    }
    if "seed" in model:
        if not isinstance(model["seed"], SCALAR):
            raise ValueError("Unexpected structured value in model metadata; export refused")
        safe["model"]["recorded_seed"] = model["seed"]
        safe["model"]["recorded_seed_semantics"] = (
            "Profile and run-schedule seed recorded by the historical pipeline; backend sampling "
            "determinism was not verified."
        )
    safe["environment"]["package_versions"] = {
        k: v for k, v in package_versions.items() if k in PACKAGE_FIELDS
    }
    _validate_protocol(safe["protocol"])
    for key, value in safe["environment"]["package_versions"].items():
        if not isinstance(value, SCALAR):
            raise ValueError("Unexpected structured package version; export refused")
    for section in ("identity", "model", "coverage", "environment", "integrity"):
        for key, value in safe[section].items():
            if key == "package_versions":
                continue
            if not isinstance(value, SCALAR):
                raise ValueError("Unexpected structured value in scalar metadata; export refused")
    if SECRET.search(json.dumps(safe)):
        raise ValueError("Credential-like content in selected metadata; export refused")
    return safe


def metadata_snapshots(project: Path) -> list[dict]:
    families = [
        ("submitted_sonnet_q7_v2", project / "outputs/q7_knowledge_v2/claude_sonnet46_full37/run_meta"),
        ("submitted_gemma_q7_v2", project / "outputs/q7_knowledge_v2_candidates/alpha01_20261001/outputs/q7_knowledge_v2/full/run_meta"),
        ("historical_gemma_rerun_baseline", project / "outputs/_archive/outputs_cleanup_20261004/full37/run_meta"),
        ("historical_context_only", project / "outputs/_archive/q7_location_assumption_v1/full37_ablations/gemma_noperp/run_meta"),
        ("historical_partial_profile", project / "outputs/_archive/q7_location_assumption_v1/full37_ablations/gemma_noflood/run_meta"),
    ]
    output = []
    for role, directory in families:
        files = sorted(directory.glob("*.json")) if directory.is_dir() else []
        family = {"role": role, "source_directory": directory.relative_to(project).as_posix(), "records": []}
        for path in files:
            record = json.loads(path.read_text(encoding="utf-8-sig"))
            if not isinstance(record, dict) or "identity" not in record or "model" not in record:
                continue
            family["records"].append({"source_file": path.name, "source_sha256": sha256(path), "saved": sanitize_run(record)})
        family["metadata_available"] = bool(family["records"])
        if role == "submitted_gemma_q7_v2" and not family["metadata_available"]:
            family.update(
                reason="No matching run_meta was located in the submitted-result candidate.",
                rerun_policy="Preserved historical versions/settings are the author-approved rerun target; they are not observed Q7-v2 execution metadata.",
            )
        output.append(family)
    return output


def _load_media_bindings(path: Path | None, manuscript_sha256: str) -> tuple[dict, str | None]:
    if path is None:
        return {}, None
    path = path.resolve(strict=True)
    receipt = json.loads(path.read_text(encoding="utf-8-sig"))
    if (not isinstance(receipt, dict) or receipt.get("schema_version", 1) != 1 or
            receipt.get("manuscript_sha256") != manuscript_sha256 or
            not isinstance(receipt.get("bindings"), dict)):
        raise ValueError("Invalid media-binding receipt; export refused")
    bindings = receipt["bindings"]
    for name, binding in bindings.items():
        required = {"high_resolution_sha256", "media_sha256", "verification"}
        if (not isinstance(name, str) or not isinstance(binding, dict) or
                not required.issubset(binding) or set(binding) - required - {"review_note"} or
                not isinstance(binding["high_resolution_sha256"], str) or
                not HEX_SHA256.fullmatch(binding["high_resolution_sha256"]) or
                not isinstance(binding["media_sha256"], str) or
                not HEX_SHA256.fullmatch(binding["media_sha256"]) or
                binding["verification"] != "display-variant-reviewed" or
                ("review_note" in binding and
                 (not isinstance(binding["review_note"], str) or not binding["review_note"].strip()))):
            raise ValueError("Invalid media-binding receipt; export refused")
    return bindings, sha256(path)


def prepare(project: Path, package: Path, code_root: Path, destination: Path,
            media_bindings: Path | None = None) -> dict:
    project, package, code_root = (path.resolve(strict=True) for path in (project, package, code_root))
    if destination.exists():
        raise FileExistsError("Snapshot destination already exists; choose a new output directory")
    main = document_catalog(package / "LLM-survey-Manuscript.docx")
    supplement = document_catalog(package / "LLM-survey-Supporting-Information.docx")
    labels = [entry["label"] for entry in main["captions"] + supplement["captions"]]
    expected = [f"Fig. {n}" for n in range(1, 13)] + ["Table 1"] + [f"Text S{n}" for n in range(1, 5)] + [f"Table S{n}" for n in range(1, 21)]
    missing_labels = sorted((Counter(expected) - Counter(labels)).elements())
    extra_labels = sorted((Counter(labels) - Counter(expected)).elements())
    if missing_labels or extra_labels:
        raise ValueError(f"Submission catalog label mismatch; missing={missing_labels}; extra={extra_labels}")
    release_path = project / "outputs/final_figures/current_release.json"
    release = json.loads(release_path.read_text(encoding="utf-8-sig"))
    source_map = release.get("source_map", {}) if isinstance(release, dict) else {}
    if not isinstance(source_map, dict):
        raise ValueError("Invalid figure release mapping")
    figure_paths = sorted((project / "paper/main/figures").glob("P[0-9][0-9]_*.png"))
    if len(figure_paths) != 12:
        raise ValueError("Expected exactly 12 high-resolution paper PNGs")
    if sorted(int(path.name[1:3]) for path in figure_paths) != list(range(1, 13)):
        raise ValueError("Expected exactly one high-resolution paper PNG for each of P01-P12")
    receipt_bindings, receipt_sha256 = _load_media_bindings(media_bindings, main["sha256"])
    figures = []
    embedded_media = Counter(main["embedded_media_sha256"])
    for path in figure_paths:
        figure_sha256 = sha256(path)
        if embedded_media[figure_sha256]:
            bound_media_sha256 = figure_sha256
            embedded_media[bound_media_sha256] -= 1
            binding = None
        else:
            declared = receipt_bindings.get(path.name)
            if (not isinstance(declared, dict) or
                    declared.get("high_resolution_sha256") != figure_sha256 or
                    not embedded_media[declared.get("media_sha256")]):
                raise ValueError(f"Figure is not bound to embedded main-document media: {path.name}")
            bound_media_sha256 = declared["media_sha256"]
            embedded_media[bound_media_sha256] -= 1
            binding = "declared-display-variant-receipt"
        figure_number = int(path.name[1:3])
        key = "paper\\" + path.name
        origin = source_map.get(key, {})
        if not isinstance(origin, dict):
            raise ValueError(f"Invalid figure release mapping: {path.name}")
        release_sha256 = origin.get("sha256") if figure_number >= 7 else None
        if figure_number >= 7:
            if not isinstance(release_sha256, str) or not HEX_SHA256.fullmatch(release_sha256):
                raise ValueError(f"Missing declared release hash: {path.name}")
            if figure_sha256 != release_sha256:
                raise ValueError(f"Figure bytes differ from the declared release: {path.name}")
        entry = {
            "path": path.relative_to(project).as_posix(),
            "sha256": figure_sha256,
            "embedded_media_sha256": bound_media_sha256,
            "binding": (binding or ("embedded_main_document_media_and_current_release"
                        if figure_number >= 7 else "embedded_main_document_media_only")),
            "release_declared_sha256": release_sha256,
        }
        figures.append(entry)
    tracked = subprocess.run(["git", "-C", str(code_root), "ls-files", "-z"], check=True, capture_output=True).stdout
    source_files = []
    for value in tracked.split(b"\0"):
        if not value:
            continue
        name = value.decode("utf-8")
        path = code_root / name
        if path.is_symlink() or not path.is_file():
            raise ValueError("Nonregular source path; export refused")
        source_files.append({"path": name, "sha256": sha256(path)})
    commit = subprocess.run(["git", "-C", str(code_root), "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", str(code_root), "status", "--porcelain"], check=True, capture_output=True).stdout.strip())
    report = {
        "schema_version": 1, "status": "CATALOGED_NOT_REPRODUCTION_ACCEPTANCE",
        "main": main, "supporting_information": supplement, "figures": figures,
        "figure_release_manifest_sha256": sha256(release_path),
        "media_binding_receipt_sha256": receipt_sha256,
        "code": {
            "commit": commit,
            "working_tree_dirty": dirty,
            "capture_scope": "Tracked file names with current working-tree bytes; untracked sources are excluded",
            "capture_semantics": "Records current tracked bytes and dirty state; this is not clean-commit or reproduction acceptance.",
            "working_tree_bytes": source_files,
        },
        "model_snapshots": metadata_snapshots(project),
        "limitations": [
            "Snapshot creation does not run or certify statistical analyses or rendering.",
            "A media-binding receipt verifies supplied hash associations; this catalog does not itself verify visual equivalence between display variants.",
            "Dirty-tree capture records provenance only and is not reproduction acceptance.",
            "Historical rerun targets are separate from missing original Q7-v2 Gemma metadata.",
            "Metadata resumed-call counts do not establish checkpoint completeness.",
            "The live legacy SI numbering registry is not the current submission catalog.",
            "Household data and model responses are not included in this snapshot.",
        ],
    }
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "submission_snapshot.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["# Submission figure and table catalog", "", "Extracted from the exact clean submission documents. This catalog does not certify that the statistical pipeline has been rerun.", ""]
    for name, document in (("Main manuscript", main), ("Supporting Information", supplement)):
        lines.extend([f"## {name}", ""])
        lines.extend(f"- **{entry['label']}**: {entry['caption']}" for entry in document["captions"])
        lines.append("")
    (destination / "figure_table_list.md").write_text("\n".join(lines), encoding="utf-8")
    return {"status": report["status"], "figures": len(figures), "catalog_entries": len(labels), "source_files": len(source_files), "output": str(destination)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--submission-package", required=True, type=Path)
    parser.add_argument("--code-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--media-bindings", type=Path,
                        help="reviewed high-resolution-to-embedded-media hash receipt")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = prepare(args.project_root, args.submission_package, args.code_root, args.output,
                     media_bindings=args.media_bindings)
    print(json.dumps(result, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
