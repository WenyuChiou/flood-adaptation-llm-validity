"""Figure initialization must not break document exports in the same process."""
import os
from pathlib import Path
import subprocess
import sys


def test_importing_figures_allows_zip_document_output():
    environment = os.environ.copy()
    environment.pop("SOURCE_DATE_EPOCH", None)
    root = Path(__file__).resolve().parents[1]
    environment["PYTHONPATH"] = os.pathsep.join([str(root), *sys.path])
    code = (
        "import io, zipfile; import floodllm.figures; "
        "output=io.BytesIO(); "
        "archive=zipfile.ZipFile(output,'w'); "
        "archive.writestr('[Content_Types].xml','<Types/>'); "
        "archive.close(); "
        "assert zipfile.ZipFile(output).read('[Content_Types].xml') == b'<Types/>'"
    )
    result = subprocess.run(
        [sys.executable, "-S", "-c", code], env=environment, cwd=root,
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
