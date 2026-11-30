"""Integration controls for the code-only publication boundary; no private data needed."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
CHECKER = ROOT / "scripts" / "check_public_files.py"
GIT = os.environ.get("GIT_EXECUTABLE", "git")


class PublicFilesTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.repo = Path(self.temp.name)
        self.git("init", "--quiet")

    def tearDown(self):
        self.temp.cleanup()

    def git(self, *args, input=None):
        return subprocess.run(
            [GIT, "-C", str(self.repo), *args], input=input,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
        ).stdout

    def put(self, name, text):
        p = self.repo / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")

    def check(self):
        p = subprocess.run(
            [sys.executable, str(CHECKER), "--repo", str(self.repo), "--git", GIT],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        return p.returncode, json.loads(p.stdout)

    def test_source_and_pinned_hash_are_allowed(self):
        self.put("README.md", "Public code documentation.\n")
        self.put("floodllm/example.py", "VALUE = 1\n")
        self.put("data/elicited/fiwg12bD3/FROZEN.sha256", "0" * 64 + "  private.csv\n")
        self.git("add", "--", "README.md", "floodllm/example.py",
                 "data/elicited/fiwg12bD3/FROZEN.sha256")
        code, result = self.check()
        self.assertEqual(code, 0)
        self.assertEqual(result["files_checked"], 3)

    def test_forced_private_artifact_is_rejected(self):
        self.put("outputs/household.csv", "synthetic_id,value\nexample,1\n")
        self.git("add", "--", "outputs/household.csv")
        code, result = self.check()
        self.assertEqual(code, 1)
        self.assertEqual(result["findings"][0]["reason"],
                         "outside-code-publication-boundary")

    def test_project_citation_and_exact_workflow_assets_are_allowed(self):
        names = ["CITATION.cff", "CITATION.bib",
                 "docs/assets/experiment-workflow.png"]
        for name in names:
            self.put(name, "Public experiment overview.\n")
            if name.endswith(".png"):
                (self.repo / name).write_bytes((ROOT / name).read_bytes())
        self.git("add", "--", *names)
        code, result = self.check()
        self.assertEqual(code, 0)
        self.assertEqual(result["files_checked"], len(names))

    def test_changed_workflow_png_is_rejected_even_at_approved_path(self):
        name = "docs/assets/experiment-workflow.png"
        self.put(name, "")
        image = (ROOT / name).read_bytes()
        (self.repo / name).write_bytes(image)
        self.git("add", "--", name)
        self.assertEqual(self.check()[0], 0)
        (self.repo / name).write_bytes(image + b"private appended content")
        self.git("add", "--", name)
        code, result = self.check()
        self.assertEqual(code, 1)
        self.assertEqual(result["findings"][0]["reason"], "unapproved-binary-content")

    def test_neighboring_documentation_artifacts_remain_private(self):
        names = ["docs/assets/households.png", "docs/assets/draft.svg",
                 "docs/assets/review.html", "docs/assets/experiment-workflow.html",
                 "docs/assets/experiment-workflow.svg", "docs/assets/experiment-workflow.svg.bak",
                 "docs/CITATION.cff", "CITATION-private.bib"]
        for name in names:
            self.put(name, "Local-only artifact.\n")
        self.git("add", "--", *names)
        code, result = self.check()
        self.assertEqual(code, 1)
        self.assertEqual(len(result["findings"]), len(names))
        self.assertTrue(all(x["reason"] == "outside-code-publication-boundary"
                            for x in result["findings"]))

    def test_forced_local_revision_tool_is_rejected(self):
        self.put("paper/apply_professor_comment_replies.py", "REPLY = 'local-only'\n")
        self.git("add", "--", "paper/apply_professor_comment_replies.py")
        code, result = self.check()
        self.assertEqual(code, 1)
        self.assertEqual(result["findings"][0]["reason"],
                         "outside-code-publication-boundary")

    def test_retired_experiments_cannot_be_force_added(self):
        names = ["src/_archive/_capture_repro.py",
                 "scripts/probe_sampling_support.py", "scripts/probe_sonnet46_sampling.py",
                 "scripts/probe_sonnet5_controls.py", "scripts/probe_sonnet_survey.py",
                 "scripts/probe_sonnet_variance.py"]
        for name in names:
            self.put(name, "VALUE = 1\n")
        self.git("add", "--", *names)
        code, result = self.check()
        self.assertEqual(code, 1)
        self.assertEqual(len(result["findings"]), len(names))
        self.assertTrue(all(x["reason"] == "outside-code-publication-boundary"
                            for x in result["findings"]))

    def test_staged_secret_is_detected_without_printing_value(self):
        token = "ghp_" + "A" * 36
        self.put("scripts/example.py", "TOKEN = " + repr(token) + "\n")
        self.git("add", "--", "scripts/example.py")
        code, result = self.check()
        self.assertEqual(code, 1)
        self.assertIn("github-token", [x["reason"] for x in result["findings"]])
        self.assertNotIn(token, json.dumps(result))

    def test_index_is_checked_instead_of_working_copy(self):
        self.put("scripts/example.py", "VALUE = 1\n")
        self.git("add", "--", "scripts/example.py")
        self.put("scripts/example.py", "TOKEN = " + repr("ghp_" + "A" * 36) + "\n")
        self.assertEqual(self.check()[0], 0)
        self.git("add", "--", "scripts/example.py")
        self.assertEqual(self.check()[0], 1)

    def test_symlink_index_entry_is_rejected(self):
        oid = self.git("hash-object", "-w", "--stdin", input=b"../../private").decode().strip()
        self.git("update-index", "--add", "--cacheinfo",
                 "120000," + oid + ",floodllm/link.py")
        code, result = self.check()
        self.assertEqual(code, 1)
        self.assertEqual(result["findings"][0]["reason"], "nonregular-file-or-submodule")

    def test_real_ignore_rules_cover_private_inputs_and_preserve_code(self):
        shutil.copyfile(ROOT / ".gitignore", self.repo / ".gitignore")
        private = [".env.local", "data/survey/records.csv", "outputs/review/log.json",
                   "paper/main/text/draft.docx", "paper/SM/recovery/copy.py",
                   ".coord/notes.json", "personal_resume.pdf",
                   "scripts/openai_api_key.txt", "floodllm/anthropic_api_key_backup.txt",
                   "paper/apply_professor_comment_replies.py",
                   "floodllm/figures/package_provisional_figures.py"]
        for name in private:
            self.assertEqual(
                subprocess.run([GIT, "-C", str(self.repo), "check-ignore", "--quiet",
                                "--no-index", "--", name]).returncode, 0, name)
        for name in ["floodllm/example.py", "paper/build_example.py",
                     "scripts/check_public_files.py", "tests/test_public_files.py",
                     "data/README.md"]:
            self.assertEqual(
                subprocess.run([GIT, "-C", str(self.repo), "check-ignore", "--quiet",
                                "--no-index", "--", name]).returncode, 1, name)

        for name in ["CITATION.cff", "CITATION.bib",
                     "docs/assets/experiment-workflow.png"]:
            self.assertEqual(
                subprocess.run([GIT, "-C", str(self.repo), "check-ignore", "--quiet",
                                "--no-index", "--", name]).returncode, 1, name)
        for name in ["docs/assets/households.png", "docs/assets/draft.svg",
                     "docs/assets/review.html", "CITATION-private.bib"]:
            self.assertEqual(
                subprocess.run([GIT, "-C", str(self.repo), "check-ignore", "--quiet",
                                "--no-index", "--", name]).returncode, 0, name)


if __name__ == "__main__":
    unittest.main()
