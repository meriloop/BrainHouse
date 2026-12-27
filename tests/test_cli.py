"""Exercise packaged module entry points without live model configuration."""

import os
import subprocess
import sys
from unittest.mock import Mock

import pytest

from brainhouse import experiment, retrieval_probe, studio


@pytest.mark.parametrize(
    "command,arguments",
    [
        (studio.main, ["--mode", "fixture-only"]),
        (studio.main, ["--mo", "local"]),
        (experiment.main, ["--l"]),
        (experiment.main, ["--local", "--allow-abstention"]),
        (experiment.main, ["--unknown", "fixture-only"]),
        (experiment.main, ["--local", "--compare-arbiters", "fixture-only", "--omit-limit"]),
        (retrieval_probe.main, ["--fixture-only"]),
    ],
)
def test_reject_before_configuration(command, arguments, monkeypatch, capsys):
    configured = Mock(side_effect=AssertionError("Unexpected provider configuration"))
    monkeypatch.setattr("brainhouse.model.PilotModel.configured", configured)
    monkeypatch.setattr(sys, "argv", ["fixture-only"])
    with pytest.raises(SystemExit) as error:
        command(arguments)
    assert error.value.code == 2
    configured.assert_not_called()
    output = capsys.readouterr()
    assert not output.out and "--help" in output.err
    assert "fixture-only" not in output.err


@pytest.mark.parametrize(
    "module", ["brainhouse", "brainhouse.pilot", "brainhouse.retrieval_probe"]
)
@pytest.mark.parametrize("failure", ["directory", "database", "cleanup"])
def test_storage_diagnostics_in_fresh_interpreter(module, failure):
    script = """
import runpy, sqlite3, sys, tempfile
module, failure = sys.argv[1:]
sys.argv = ["fixture-only"]
def unavailable(*args, **kwargs):
    raise PermissionError("fixture-only")
def locked(*args, **kwargs):
    raise sqlite3.OperationalError("fixture-only")
class FailedCleanup(tempfile.TemporaryDirectory):
    def cleanup(self):
        super().cleanup()
        raise PermissionError("fixture-only")
if failure == "database":
    sqlite3.connect = locked
else:
    tempfile.TemporaryDirectory = unavailable if failure == "directory" else FailedCleanup
runpy.run_module(module, run_name="__main__")
"""
    result = subprocess.run(
        [sys.executable, "-c", script, module, failure],
        capture_output=True,
        timeout=15,
        env={k: v for k, v in os.environ.items() if not k.upper().startswith("BRAINHOUSE_")},
    )
    assert result.returncode == 1
    assert result.stderr.strip() == b"Temporary storage unavailable or cleanup failed"
    assert b"fixture-only" not in result.stdout
