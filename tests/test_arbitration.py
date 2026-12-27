"""Compare the final handoff without running another council on a provider."""

import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from brainhouse.experiment import compare_arbiters
from brainhouse.model import PilotModel
from brainhouse.session import RecordedModel, session

SAMPLE = Path(__file__).resolve().parents[1] / "docs" / "pilot-over-capacity.json"


def test_recording_inspection_is_offline(endpoint, monkeypatch):
    monkeypatch.setenv("BRAINHOUSE_ORIGIN", endpoint.origin)
    monkeypatch.setenv("BRAINHOUSE_MODEL", "fixture")
    result = subprocess.run(
        [sys.executable, "-m", "brainhouse.experiment", "--compare-arbiters", str(SAMPLE)],
        check=True,
        capture_output=True,
    )
    report = json.loads(result.stdout)
    assert report["mode"] == "offline" and not endpoint.calls
    assert report["attempts"] == [] and report["model_requests"] == 0
    assert report["expected"] == 12 and report["recorded_answer"] == 14
    assert report["measurements"] == report["limits"] == {"support": 12, "servers": 25}
    assert report["revisions"] == {"support": 14, "servers": 17}


@pytest.mark.parametrize("reverse", [False, True])
def test_only_arbitration_reaches_local_endpoint(endpoint, reverse):
    endpoint.replies = ['{"count":10}', '{"count":15}']
    model = PilotModel("local", endpoint.origin, "fixture")
    result = compare_arbiters(SAMPLE, model, measurements_first=reverse)
    assert result["model_requests"] == len(endpoint.calls) == 2
    attempts = result["attempts"]
    assert [a["count"] for a in attempts] == [10, 15]
    assert [a["capacity_delta"] for a in attempts] == [-2, 3]
    assert all(a["error"] is None and a["latency_ms"] >= 0 for a in attempts)
    variants = ["revisions_only", "with_measurements"]
    if reverse:
        variants.reverse()
    assert [a["variant"] for a in attempts] == variants
    prompts = {v: call[2]["messages"] for v, call in zip(variants, endpoint.calls, strict=True)}
    base, measured = prompts["revisions_only"], prompts["with_measurements"]
    assert base[0] == measured[0]
    assert "14 invitations" in base[1]["content"] and "17 invitations" in base[1]["content"]
    assert "12" not in base[1]["content"] and "25" not in base[1]["content"]
    assert measured[1]["content"] == (
        base[1]["content"] + "\nMeasured limits override conflicting recommendations."
        "\nsupport: 12\nservers: 25"
    )
    for marker in ("discard-me", "fixture", endpoint.origin, "invitations"):
        assert marker not in str(result)


def test_recorded_cloud_origin_cannot_enable_cloud_calls(tmp_path, endpoint):
    frames = []
    session(0, 9, frames.append, model=RecordedModel("cloud", [0, 9, 0, 9, 1, 2, 1]))
    file = tmp_path / "pilot.json"
    file.write_text(json.dumps(frames), encoding="utf8")
    with pytest.raises(ValueError):
        compare_arbiters(file, PilotModel("cloud", "https://example.invalid", "fixture"))
    endpoint.replies = ["discard-me", '{"count":0}']
    report = compare_arbiters(file, PilotModel("local", endpoint.origin, "fixture"))
    failed, second = report["attempts"]
    assert failed["error"] == "invalid" and failed["capacity_delta"] is None
    assert second["capacity_delta"] == 0 and second["count"] == 0
    assert report["model_requests"] == len(endpoint.calls) == 2
    assert "discard-me" not in str(report)


def test_equivalent_decimal_notation_keeps_source_and_limit_values(tmp_path):
    raw = SAMPLE.read_bytes()
    edited = raw.replace(b'"id": 1,', b'"id": 100e-2,', 1)
    edited = edited.replace(b'"support": 12,', b'"support": 12.0,', 1)
    assert edited != raw
    path = tmp_path / "pilot.json"
    path.write_bytes(edited)
    report = compare_arbiters(path)
    assert report == compare_arbiters(SAMPLE)
    assert type(report["limits"]["support"]) is int


def test_mismatched_or_incomplete_recordings_make_no_requests(tmp_path):
    raw = SAMPLE.read_bytes()
    frames = json.loads(raw)
    file = tmp_path / "pilot.json"
    provider = Mock(mode="local")
    for invalid in (
        raw + b" " * 262144,
        raw.replace(b'"seq"', b'"seq":1,"seq"', 1),
        raw.replace(b'"id": 1,', b'"id": 1.0000000000000001,', 1),
        raw.replace(b'"energy": 0.95', b'"energy": 0.95000000000000001', 1),
        raw.replace(b'"score": 0.338', b'"score": 0.33800000000000001', 1),
        json.dumps(frames[:-1]).encode(),
        json.dumps([dict(frames[0], schema=True), *frames[1:]]).encode(),
        json.dumps([dict(frames[0], extra="discard-me"), *frames[1:]]).encode(),
        raw.replace(b"14 invitations", b"14 invitations discard-me", 1),
        b"[" * 5000,
        b"null",
    ):
        assert invalid != raw
        file.write_bytes(invalid)
        with pytest.raises(ValueError, match="complete, matching"):
            compare_arbiters(file, provider)
    provider.count.assert_not_called()
