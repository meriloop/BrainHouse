"""Exercise packaged module entry points without live model configuration."""

import os
import subprocess
import sys
from unittest.mock import Mock

import pytest

from brainhouse import experiment, retrieval_probe, studio


@pytest.mark.parametrize("entry", ["studio", "experiment"])
@pytest.mark.parametrize(
    "origin,model,setting",
    [
        ("", "fixture-only", "BRAINHOUSE_ORIGIN"),
        ("http://127.0.0.1/fixture-only", "fixture-only", "BRAINHOUSE_ORIGIN"),
        ("http://127.0.0.1:0", "fixture-only", "BRAINHOUSE_ORIGIN"),
        ("http://127.0.0.1:99999", "fixture-only", "BRAINHOUSE_ORIGIN"),
        ("http://127.0.0.1", "", "BRAINHOUSE_MODEL"),
        ("http://127.0.0.1", "fixture-only\nextra", "BRAINHOUSE_MODEL"),
        ("http://127.0.0.1", " fixture-only ", "BRAINHOUSE_MODEL"),
        ("http://127.0.0.1", "fixture-only" * 25, "BRAINHOUSE_MODEL"),
    ],
)
def test_provider_diagnostic_names_setting_without_its_value(
    monkeypatch, capsys, entry, origin, model, setting
):
    monkeypatch.setenv("BRAINHOUSE_ORIGIN", origin)
    monkeypatch.setenv("BRAINHOUSE_MODEL", model)
    blocked = Mock(side_effect=AssertionError("Unexpected run"))
    monkeypatch.setattr(studio, "Studio", blocked)
    monkeypatch.setattr(experiment, "evaluate", blocked)
    with pytest.raises(SystemExit) as problem:
        if entry == "studio":
            studio.main(["--mode", "local"])
        else:
            experiment.main(["--local"])
    output = capsys.readouterr()
    assert problem.value.code == 2 and not output.out
    assert setting in output.err
    assert "fixture-only" not in output.err
    blocked.assert_not_called()


def test_studio_rejects_model_port_collision_before_binding(endpoint, monkeypatch, capsys):
    monkeypatch.setenv("BRAINHOUSE_ORIGIN", endpoint.origin)
    monkeypatch.setenv("BRAINHOUSE_MODEL", "fixture-only")
    bind = Mock(side_effect=AssertionError("Unexpected bind"))
    monkeypatch.setattr(studio.Studio, "server_bind", bind)
    with pytest.raises(SystemExit) as problem:
        studio.main(["--mode", "local", "--port", str(endpoint.server_port)])
    output = capsys.readouterr()
    assert problem.value.code == 2 and not output.out
    assert "model server" in output.err and "--port 0" in output.err
    assert "fixture-only" not in output.err and endpoint.origin not in output.err
    assert not endpoint.calls
    bind.assert_not_called()


def test_studio_handles_default_and_os_selected_model_port(monkeypatch):
    provider = studio.PilotModel("local", "http://127.0.0.1", "fixture")

    def select_port(server, address, handler):
        assert address == ("127.0.0.1", 0)
        server.server_port = 80

    close = Mock()
    monkeypatch.setattr(studio.ThreadingHTTPServer, "__init__", select_port)
    monkeypatch.setattr(studio.Studio, "server_close", close)
    with pytest.raises(studio.ModelPortConflict):
        studio.Studio(80, model=provider)
    close.assert_not_called()
    with pytest.raises(studio.ModelPortConflict):
        studio.Studio(0, model=provider)
    close.assert_called_once_with()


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
