from unittest.mock import Mock

import pytest

from brainhouse import Agent
from brainhouse.experiment import ARMS, CASES, Trial, evaluate
from brainhouse.model import PilotModel, ProviderError


def test_paired_controls():
    report = evaluate()
    assert report["mode"] == "rules"
    for arm in ARMS:
        rows = report["trials"][arm]
        assert [tuple(row["limits"]) for row in rows] == list(CASES)
        summary = report["summary"][arm]
        council = arm.startswith("council")
        assert summary["accuracy"] == summary["all_fact_coverage"] == 1
        assert summary["current_coverage"] == 1
        assert summary["calls"] == len(CASES) * (7 if council else 1)
        assert summary["isolation_checks"] == len(CASES) * (2 if council else 0)
        assert summary["violations"] == summary["model_requests"] == 0
        assert not summary["errors"]
        assert summary["median_ms"] >= 0


@pytest.mark.parametrize("role", ["single", "council"])
def test_same_prompts_and_uncorrected_wrong_answer(role):
    prompts = []
    for source in ("context", "memory"):
        provider = Mock(mode="local")
        provider.count.return_value = 71
        row = Trial(f"{role}-{source}", provider).run(7, 44)
        assert row["answer"] == 71 and not row["correct"] and not row["error"]
        assert row["model_requests"] == provider.count.call_count
        prompts.append(provider.count.call_args_list)
    assert prompts[0] == prompts[1]
    if role == "council":
        assert "for servers:" not in prompts[0][0].args[1]
        assert "for support:" not in prompts[0][1].args[1]


def test_missing_recall_is_not_repaired(monkeypatch):
    monkeypatch.setattr(Agent, "recall", lambda *args: [])
    missing = Trial("single-memory", None).run(13, 18)
    assert missing["error"] == "missing_evidence"
    assert missing["current_seen"] == 0
    assert missing["answer"] is None
    assert Trial("single-context", None).run(13, 18)["answer"] == 13


def test_isolation_failure_stops_before_inference(monkeypatch):
    monkeypatch.setattr(
        Agent, "recall", lambda *args: [{"text": "Pilot capacity for servers: 25"}]
    )
    provider = Mock(mode="local")
    row = Trial("council-memory", provider).run(12, 25)
    assert row["violations"] == 1 and row["error"] == "isolation"
    assert row["model_requests"] == 0
    provider.count.assert_not_called()


def test_provider_errors_remain_in_denominator():
    provider = Mock(mode="local")
    provider.count.side_effect = ProviderError("not reported")
    summary = evaluate(provider)["summary"]
    for metrics in summary.values():
        assert metrics["accuracy"] == metrics["wrong_answers"] == 0
        assert metrics["errors"] == {"provider": len(CASES)}
        assert metrics["model_requests"] == len(CASES)


def test_cloud_mode_disallowed():
    with pytest.raises(ValueError):
        evaluate(PilotModel("cloud", "https://example.invalid", "fixture"))
