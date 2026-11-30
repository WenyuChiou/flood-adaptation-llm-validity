"""Snapshot privacy and provenance controls; standard-library-only fixtures."""
import importlib.util
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("reviewer_snapshot", ROOT / "scripts/prepare_reviewer_snapshot.py")
SNAPSHOT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SNAPSHOT)


def _write_document(path, labels, media):
    paragraphs = "".join(
        f"<w:p><w:r><w:t>{label}. Synthetic caption.</w:t></w:r></w:p>" for label in labels
    )
    xml = (
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{paragraphs}</w:body></w:document>"
    ).encode("utf-8")
    with ZipFile(path, "w") as archive:
        archive.writestr("word/document.xml", xml)
        for index, content in enumerate(media, 1):
            archive.writestr(f"word/media/image{index}.png", content)


def _synthetic_snapshot_inputs(root):
    project = root / "project"
    package = root / "package"
    code = root / "code"
    figures_dir = project / "paper/main/figures"
    release_dir = project / "outputs/final_figures"
    figures_dir.mkdir(parents=True)
    release_dir.mkdir(parents=True)
    package.mkdir()
    code.mkdir()

    media = []
    source_map = {}
    for number in range(1, 13):
        content = f"synthetic-png-{number}".encode("ascii")
        media.append(content)
        name = f"P{number:02d}_figure.png"
        (figures_dir / name).write_bytes(content)
        if number >= 7:
            source_map["paper\\" + name] = {"sha256": hashlib.sha256(content).hexdigest()}
    (release_dir / "current_release.json").write_text(
        json.dumps({"source_map": source_map}), encoding="utf-8"
    )
    _write_document(
        package / "LLM-survey-Manuscript.docx",
        [f"Fig. {number}" for number in range(1, 13)] + ["Table 1"],
        media,
    )
    _write_document(
        package / "LLM-survey-Supporting-Information.docx",
        [f"Text S{number}" for number in range(1, 5)] +
        [f"Table S{number}" for number in range(1, 21)],
        [],
    )
    subprocess.run(["git", "init", "-q", str(code)], check=True)
    subprocess.run(["git", "-C", str(code), "config", "user.email", "fixture@example.invalid"], check=True)
    subprocess.run(["git", "-C", str(code), "config", "user.name", "Fixture"], check=True)
    tracked = code / "tracked.py"
    tracked.write_text("VALUE = 1\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(code), "add", "tracked.py"], check=True)
    subprocess.run(["git", "-C", str(code), "commit", "-q", "-m", "fixture"], check=True)
    tracked.write_text("VALUE = 2\n", encoding="utf-8")
    return project, package, code


def _write_display_variant_receipt(root, project, package):
    media = [f"display-variant-media-{number}".encode("ascii") for number in range(1, 13)]
    manuscript = package / "LLM-survey-Manuscript.docx"
    _write_document(
        manuscript,
        [f"Fig. {number}" for number in range(1, 13)] + ["Table 1"],
        media,
    )
    receipt = {
        "schema_version": 1,
        "manuscript_sha256": SNAPSHOT.sha256(manuscript),
        "bindings": {},
    }
    for number, embedded in enumerate(media, 1):
        name = f"P{number:02d}_figure.png"
        receipt["bindings"][name] = {
            "high_resolution_sha256": SNAPSHOT.sha256(project / "paper/main/figures" / name),
            "media_sha256": hashlib.sha256(embedded).hexdigest(),
            "verification": "display-variant-reviewed",
            "review_note": "Synthetic fixture display variant reviewed.",
        }
    path = root / "media_bindings.json"
    path.write_text(json.dumps(receipt), encoding="utf-8")
    return path, receipt


class ReviewerSnapshotTests(unittest.TestCase):
    def test_private_fields_and_unrecorded_values_are_not_promoted(self):
        record = {
            "identity": {"arm": "example", "run_id": 1, "household_id": "private-profile"},
            "model": {"model": "example-model", "top_p": None, "seed": 42, "api_key": "private-key"},
            "protocol": {"prompt_sha256": {"SC": "a" * 64}, "raw_prompt": "private-profile"},
            "environment": {"host": "private-host", "python_version": "3.14.0", "package_versions": {"numpy": "2.4.2", "private_extension": "private-name"}},
            "coverage": {"n_profiles_completed": 0, "raw_responses": ["private-response"]},
        }
        result = SNAPSHOT.sanitize_run(record)
        self.assertIsNone(result["model"]["top_p"])
        self.assertEqual(result["model"]["recorded_seed"], 42)
        self.assertNotIn("seed", result["model"])
        self.assertIn("not verified", result["model"]["recorded_seed_semantics"])
        self.assertEqual(result["coverage"]["n_profiles_completed"], 0)
        serialized = json.dumps(result)
        for private in ("private-profile", "private-key", "private-host", "private-name", "private-response"):
            self.assertNotIn(private, serialized)

    def test_credential_families_fail_without_echoing_values(self):
        credentials = [
            "sk-ant-" + "Z" * 30,
            "sk-" + "A" * 32,
            "ghp_" + "B" * 36,
            "github_pat_" + "C" * 30,
            "AKIA" + "D" * 16,
            "-----BEGIN " + "OPENSSH PRIVATE KEY-----",
            "https" + "://user:password" + "@example.invalid/path",
        ]
        for credential in credentials:
            with self.subTest(prefix=credential[:8]):
                with self.assertRaises(ValueError) as caught:
                    SNAPSHOT.sanitize_run({"model": {"model": credential}})
                self.assertNotIn(credential, str(caught.exception))

    def test_nested_payload_in_scalar_field_is_rejected(self):
        with self.assertRaises(ValueError):
            SNAPSHOT.sanitize_run({"model": {"model": {"private": "not-a-model-id"}}})

    def test_selected_protocol_and_package_structures_are_validated(self):
        invalid_records = [
            {"protocol": {"prompt_variant": {"nested": "payload"}}},
            {"protocol": {"n_items_per_construct": {"UNKNOWN": 3}}},
            {"protocol": {"n_items_per_construct": {"SC": True}}},
            {"protocol": {"prompt_sha256": {"SC": "not-a-sha256"}}},
            {"protocol": {"adaptation_items": ["unknown-action"]}},
            {"environment": {"package_versions": {"numpy": {"nested": "payload"}}}},
        ]
        for record in invalid_records:
            with self.subTest(record=record):
                with self.assertRaises(ValueError):
                    SNAPSHOT.sanitize_run(record)

    def test_valid_protocol_maps_and_known_adaptation_items_are_preserved(self):
        digest = "a" * 64
        result = SNAPSHOT.sanitize_run({
            "protocol": {
                "prompt_variant": "synthetic",
                "item_text_sha256": digest,
                "n_items_per_construct": {"SC": 6, "FE": 1},
                "prompt_sha256": {"SC": digest},
                "adaptation_items": ["FI", "HE", "insurance"],
            },
            "environment": {"package_versions": {"numpy": "2.4.2"}},
        })
        self.assertEqual(result["protocol"]["prompt_sha256"], {"SC": digest})
        self.assertEqual(result["environment"]["package_versions"], {"numpy": "2.4.2"})

    def test_missing_gemma_metadata_remains_distinct_from_historical_baseline(self):
        with tempfile.TemporaryDirectory() as temporary:
            families = SNAPSHOT.metadata_snapshots(Path(temporary))
        submitted = next(row for row in families if row["role"] == "submitted_gemma_q7_v2")
        self.assertFalse(submitted["metadata_available"])
        self.assertEqual(submitted["records"], [])
        self.assertIn("not observed Q7-v2", submitted["rerun_policy"])

    def test_caption_catalog_uses_final_view_and_does_not_export_body(self):
        xml = b'''<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>
        <w:p><w:r><w:t>Private manuscript prose.</w:t></w:r></w:p>
        <w:p><w:del><w:r><w:delText>Fig. 99. Removed caption.</w:delText></w:r></w:del></w:p>
        <w:p><w:ins><w:r><w:t>Fig. 1. Current caption.</w:t></w:r></w:ins></w:p>
        </w:body></w:document>'''
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "example.docx"
            with ZipFile(path, "w") as archive:
                archive.writestr("word/document.xml", xml)
                archive.writestr("word/media/image1.png", b"fixture-image")
            result = SNAPSHOT.document_catalog(path)
        self.assertEqual(result["captions"], [{"label": "Fig. 1", "caption": "Current caption."}])
        self.assertNotIn("Private manuscript prose", json.dumps(result))
        self.assertEqual(len(result["embedded_media_sha256"]), 1)

    def test_prepare_binds_all_figures_and_records_dirty_capture_as_nonacceptance(self):
        with tempfile.TemporaryDirectory() as temporary:
            project, package, code = _synthetic_snapshot_inputs(Path(temporary))
            destination = Path(temporary) / "snapshot"
            result = SNAPSHOT.prepare(project, package, code, destination)
            report = json.loads((destination / "submission_snapshot.json").read_text(encoding="utf-8"))
        self.assertEqual(result["figures"], 12)
        self.assertEqual(result["catalog_entries"], 37)
        self.assertEqual(
            [figure["binding"] for figure in report["figures"]],
            ["embedded_main_document_media_only"] * 6 +
            ["embedded_main_document_media_and_current_release"] * 6,
        )
        self.assertTrue(report["code"]["working_tree_dirty"])
        self.assertIn("not clean-commit or reproduction acceptance", report["code"]["capture_semantics"])

    def test_prepare_rejects_missing_release_hash_for_p07(self):
        with tempfile.TemporaryDirectory() as temporary:
            project, package, code = _synthetic_snapshot_inputs(Path(temporary))
            release_path = project / "outputs/final_figures/current_release.json"
            release = json.loads(release_path.read_text(encoding="utf-8"))
            del release["source_map"]["paper\\P07_figure.png"]
            release_path.write_text(json.dumps(release), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Missing declared release hash: P07_figure.png"):
                SNAPSHOT.prepare(project, package, code, Path(temporary) / "snapshot")

    def test_prepare_rejects_figure_not_matching_embedded_media(self):
        with tempfile.TemporaryDirectory() as temporary:
            project, package, code = _synthetic_snapshot_inputs(Path(temporary))
            (project / "paper/main/figures/P01_figure.png").write_bytes(b"changed-figure")
            with self.assertRaisesRegex(ValueError, "not bound to embedded main-document media"):
                SNAPSHOT.prepare(project, package, code, Path(temporary) / "snapshot")

    def test_prepare_accepts_reviewed_display_variant_receipt(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            project, package, code = _synthetic_snapshot_inputs(root)
            receipt_path, _receipt = _write_display_variant_receipt(root, project, package)
            receipt_sha256 = SNAPSHOT.sha256(receipt_path)
            destination = root / "snapshot"
            SNAPSHOT.prepare(
                project, package, code, destination, media_bindings=receipt_path
            )
            report = json.loads((destination / "submission_snapshot.json").read_text(encoding="utf-8"))
        self.assertEqual(
            [figure["binding"] for figure in report["figures"]],
            ["declared-display-variant-receipt"] * 12,
        )
        self.assertEqual(report["media_binding_receipt_sha256"], receipt_sha256)
        self.assertTrue(any("does not itself verify visual equivalence" in row
                            for row in report["limitations"]))

    def test_prepare_rejects_incorrect_display_variant_receipt_hashes(self):
        for field in ("manuscript_sha256", "high_resolution_sha256", "media_sha256"):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                project, package, code = _synthetic_snapshot_inputs(root)
                receipt_path, receipt = _write_display_variant_receipt(root, project, package)
                if field == "manuscript_sha256":
                    receipt[field] = "0" * 64
                else:
                    receipt["bindings"]["P01_figure.png"][field] = "0" * 64
                receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
                with self.assertRaises(ValueError):
                    SNAPSHOT.prepare(
                        project, package, code, root / "snapshot", media_bindings=receipt_path
                    )

    def test_catalog_error_reports_only_missing_and_extra_labels(self):
        with tempfile.TemporaryDirectory() as temporary:
            project, package, code = _synthetic_snapshot_inputs(Path(temporary))
            media = [f"synthetic-png-{number}".encode("ascii") for number in range(1, 13)]
            _write_document(
                package / "LLM-survey-Manuscript.docx",
                [f"Fig. {number}" for number in range(1, 12)] + ["Fig. 99", "Table 1"],
                media,
            )
            with self.assertRaises(ValueError) as caught:
                SNAPSHOT.prepare(project, package, code, Path(temporary) / "snapshot")
        self.assertEqual(
            str(caught.exception),
            "Submission catalog label mismatch; missing=['Fig. 12']; extra=['Fig. 99']",
        )


if __name__ == "__main__":
    unittest.main()
