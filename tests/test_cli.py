import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_root_help_contains_new_commands():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "run.py"), "--help"],
        capture_output=True,
        text=True,
        check=True,
        cwd=str(ROOT.parent),
    )
    help_text = proc.stdout
    assert "bootstrap-placeholders" in help_text
    assert "prepare-splits" in help_text
    assert "build-features" in help_text
    assert "export-task3-assets" in help_text
    assert "train-model" in help_text
    assert "evaluate-model" in help_text
    assert "predict-samples" in help_text
    assert "run-demo-pipeline" in help_text
