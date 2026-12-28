"""Compare the final handoff without running another council on a provider."""

import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import pytest

from brainhouse.experiment import compare_arbiters, compare_reviews, main
from brainhouse.model import PilotModel, ProviderError
from brainhouse.session import RecordedModel, session

SAMPLE = Path(__file__).resolve().parents[1] / "docs" / "pilot-over-capacity.json"


@pytest.mark.parametrize(
    "failure, message",
    [
        ("read", "Cannot read the recording"),
        ("invalid", "complete, matching"),
        ("setup", "Temporary storage unavailable"),
        ("sources", "Cannot verify saved proposal sources"),
        ("cleanup", "Temporary replay files may remain"),
        ("sources_cleanup", "Cannot verify saved proposal sources"),
    ],
)
def test_replay_failure_stops_before_requests(failure, message, tmp_path, monkeypatch, capsys):
    class FailingCleanup(TemporaryDirectory):
        def cleanup(self):
            super().cleanup()
            raise PermissionError("discard-me")

    model = Mock(mode="local")
    monkeypatch.setattr(PilotModel, "configured", Mock(return_value=model))
    path = tmp_path / "discard-me.json"
    if failure != "read":
        path.write_bytes(b"[]" if failure == "invalid" else SAMPLE.read_bytes())
    if failure == "setup":
        monkeypatch.setattr(
            "brainhouse.session.TemporaryDirectory", Mock(side_effect=OSError("discard-me"))
        )
    if failure in ("sources", "sources_cleanup"):
        monkeypatch.setattr("brainhouse.Agent.episode_sources", Mock(return_value=[]))
    if failure in ("cleanup", "sources_cleanup"):
        monkeypatch.setattr("brainhouse.session.TemporaryDirectory", FailingCleanup)
    with pytest.raises(SystemExit) as exc:
        main(["--local", "--compare-arbiters", str(path)])
    output = capsys.readouterr()
    assert exc.value.code == 2 and not output.out
    assert message in output.err
    assert ("Temporary replay files may remain" in output.err) == failure.endswith("cleanup")
    assert "discard-me" not in output.err
    assert not model.mock_calls


def test_offline_review_plan_has_no_invented_results(endpoint, monkeypatch, capsys):
    monkeypatch.setenv("BRAINHOUSE_ORIGIN", endpoint.origin)
    monkeypatch.setenv("BRAINHOUSE_MODEL", "fixture")
    main(["--compare-reviews", str(SAMPLE)])
    report = json.loads(capsys.readouterr().out)
    assert report["mode"] == "offline" and report["model_requests"] == 0
    assert not endpoint.calls and not report["attempts"]
    assert report["recorded_revision_min"] == report["recorded_answer"] == 14
    assert report["review_positions"] is None
    assert (
        report["recorded_positions"]
        == compare_arbiters(SAMPLE)["recorded_positions"]
        == {
            "gap_before": 8,
            "gap_after": 3,
            "gap_change": -5,
            "capacity_delta_before": 0,
            "capacity_delta_after": 2,
            "absolute_error_change": 2,
        }
    )
    assert report["expected"] == 12
    assert [c["peer_review"] for c in report["plan"]] == [None, 16, 14, None]
    assert set(report["revision_min"].values()) == {None}
    assert set(report["with_minus_without"].values()) == {None}
    assert report["absolute_error_change"] is None


@pytest.mark.parametrize("reverse", [False, True])
def test_review_control_changes_only_peer_line(endpoint, monkeypatch, capsys, reverse):
    monkeypatch.setenv("BRAINHOUSE_ORIGIN", endpoint.origin)
    monkeypatch.setenv("BRAINHOUSE_MODEL", "fixture")
    values = [12, 14, 17, 20] if not reverse else [14, 12, 20, 17]
    endpoint.replies = [json.dumps({"count": v}) for v in values]
    main(
        ["--local", "--compare-reviews", str(SAMPLE), *(["--reverse-order"] if reverse else [])]
    )
    raw = capsys.readouterr().out
    assert all(x not in raw for x in ("discard-me", "fixture", endpoint.origin, "invitations"))
    report = json.loads(raw)
    assert report["model_requests"] == len(endpoint.calls) == 4
    assert report["with_minus_without"] == {"support": 2, "servers": -3}
    assert report["revision_min"] == {"with_review": 14, "without_review": 12}
    assert report["absolute_error_change"] == 2
    assert report["review_positions"] == report["recorded_positions"]
    assert [r["own_limit_delta"] for r in report["attempts"]] == (
        [2, 0, -5, -8] if reverse else [0, 2, -8, -5]
    )
    prompts = {}
    for info, attempt, call in zip(
        report["plan"], report["attempts"], endpoint.calls, strict=True
    ):
        messages = call[2]["messages"]
        assert attempt["stage"] == "revise" and attempt["actor"] == info["actor"]
        assert (
            info["input_chars"]
            == attempt["input_chars"]
            == sum(len(m["content"]) for m in messages)
        )
        prompts[info["actor"], info["variant"]] = messages
    for team, peer, review, offer, limit in (
        ("support", "servers", 16, 12, 12),
        ("servers", "support", 14, 20, 25),
    ):
        a, b = prompts[team, "without_review"], prompts[team, "with_review"]
        assert a[0] == b[0]
        base = a[1]["content"]
        assert f"Team: {team}" in base and f"I propose {offer} invitations." in base
        assert f"measured capacity: {limit}." in base and peer not in base
        line = f"{peer}: My recommended upper bound is {review} invitations.\n"
        assert b[1]["content"].replace(line, "") == base and b[1]["content"].count(line) == 1


@pytest.mark.parametrize("reverse", [False, True])
def test_review_number_changes_only_one_digit_and_repeats_each_input(
    endpoint, monkeypatch, capsys, reverse
):
    monkeypatch.setenv("BRAINHOUSE_ORIGIN", endpoint.origin)
    monkeypatch.setenv("BRAINHOUSE_MODEL", "fixture")
    # Support varies across repeats, Servers stays constant.
    replies = [12, 11, 10, 14] if reverse else [11, 12, 14, 10]
    endpoint.replies = [json.dumps({"count": n}) for n in replies + [20] * 4]
    main(
        [
            "--local",
            "--compare-reviews",
            str(SAMPLE),
            "--vary-review",
            *(["--reverse-order"] if reverse else []),
        ]
    )
    raw = capsys.readouterr().out
    assert all(x not in raw for x in ("fixture", "discard-me", endpoint.origin, "invitations"))
    report = json.loads(raw)
    assert report["model_requests"] == len(endpoint.calls) == 8
    assert report["sensitivity"] == {
        "support": dict(
            recommendation_change=-5,
            shifted_minus_recorded=[-1, -4],
            repeat_change={"recorded": 2, "shifted": -1},
        ),
        "servers": dict(
            recommendation_change=5,
            shifted_minus_recorded=[0, 0],
            repeat_change={"recorded": 0, "shifted": 0},
        ),
    }
    for offset, original, shifted in ((0, 16, 11), (4, 14, 19)):
        a, b, c, d = [call[2] for call in endpoint.calls[offset : offset + 4]]
        assert a == d and b == c
        first, second = json.dumps(a), json.dumps(b)
        assert sum(x != y for x, y in zip(first, second, strict=True)) == 1
        if (offset == 0) != reverse:
            first, second = second, first
        assert f"bound is {original} invitations." in first
        assert first.replace(f"bound is {original}", f"bound is {shifted}") == second
    for info, attempt, call in zip(
        report["plan"], report["attempts"], endpoint.calls, strict=True
    ):
        assert (
            info["input_chars"]
            == attempt["input_chars"]
            == sum(len(m["content"]) for m in call[2]["messages"])
        )
        assert all(info[key] == attempt[key] for key in ("variant", "actor", "repeat"))


def test_review_shift_respects_boundaries_and_omits_only_failed_comparisons(endpoint, tmp_path):
    frames = []
    session(0, 999, frames.append, model=RecordedModel("local", [0, 999, 999, 0, 0, 999, 0]))
    file = tmp_path / "pilot.json"
    file.write_text(json.dumps(frames), encoding="utf8")
    plan = compare_reviews(file, vary_review=True)
    assert plan["model_requests"] == 0 and not plan["attempts"]
    assert [row["peer_review"] for row in plan["plan"]] == [5, 0, 0, 5, 999, 994, 994, 999]
    for actor in plan["sensitivity"].values():
        assert actor["shifted_minus_recorded"] == [None, None]
        assert set(actor["repeat_change"].values()) == {None}
    endpoint.replies = ["invalid"] + ['{"count":0}'] * 7
    report = compare_reviews(
        file, PilotModel("local", endpoint.origin, "fixture"), vary_review=True
    )
    assert len(endpoint.calls) == 8
    assert report["attempts"][0]["error"] == "invalid"
    assert report["sensitivity"]["support"]["shifted_minus_recorded"] == [None, 0]
    assert report["sensitivity"]["support"]["repeat_change"] == {"shifted": None, "recorded": 0}
    assert report["sensitivity"]["servers"]["shifted_minus_recorded"] == [0, 0]


def test_vary_review_requires_recording_before_provider_configuration(monkeypatch):
    configured = Mock()
    monkeypatch.setattr(PilotModel, "configured", configured)
    with pytest.raises(SystemExit) as error:
        main(["--local", "--vary-review"])
    assert error.value.code == 2
    configured.assert_not_called()


def test_review_failure_has_no_single_speaker_minimum(endpoint, tmp_path):
    model = PilotModel("local", endpoint.origin, "fixture")
    frames = json.loads(SAMPLE.read_bytes())
    frames[6]["text"] = "discard-me"
    path = tmp_path / "changed.json"
    path.write_text(json.dumps(frames), encoding="utf8")
    with pytest.raises(ValueError):
        compare_reviews(path, model)
    with pytest.raises(ValueError):
        compare_reviews(SAMPLE, PilotModel("cloud", "https://example.invalid", "fixture"))
    assert not endpoint.calls
    endpoint.replies = ['{"count":0}', "invalid", '{"count":7}', '{"count":8}']
    result = compare_reviews(SAMPLE, model)
    assert result["model_requests"] == len(endpoint.calls) == 4
    assert result["attempts"][1]["error"] == "invalid"
    assert result["revision_min"] == {"without_review": 0, "with_review": None}
    assert result["with_minus_without"] == {"support": None, "servers": -1}
    assert result["absolute_error_change"] is None
    assert result["review_positions"] is None
    assert result["recorded_positions"]["gap_change"] == -5


def test_unanimous_replies_can_be_less_accurate_than_split_replies(endpoint):
    endpoint.replies = [json.dumps({"count": n}) for n in (11, 0, 0, 18)]
    result = compare_reviews(SAMPLE, PilotModel("local", endpoint.origin, "fixture"))
    assert result["review_positions"] == dict(
        gap_before=7,
        gap_after=0,
        gap_change=-7,
        capacity_delta_before=-1,
        capacity_delta_after=-12,
        absolute_error_change=11,
    )
    assert result["absolute_error_change"] == 11
    assert result["recorded_positions"]["absolute_error_change"] == 2
    assert len(endpoint.calls) == 4


def test_live_arbiter_handoff(endpoint, tmp_path):
    endpoint.replies = ['{"count":999}'] * 7
    frames = []
    model = PilotModel("local", endpoint.origin, "fixture")
    session(0, 999, frames.append, model=model)
    assert len(endpoint.calls) == 7
    prompt = endpoint.calls[-1][2]["messages"][-1]["content"]
    assert prompt.endswith("support: 0\nservers: 999")
    assert [e["seq"] for e in frames if "arbiter_measurements" in e] == [10]
    assert frames[9]["arbiter_measurements"] == {"support": 0, "servers": 999}
    file = tmp_path / "example.json"
    file.write_text(json.dumps(frames))
    report = compare_arbiters(file)
    assert report["recorded_arbiter_measurements"] == report["limits"] == frames[0]["limits"]
    assert report["recorded_answer"] == 999
    assert report["model_requests"] == 0
    for bad in (
        None,
        {},
        {"support": False, "servers": 999},
        {"support": 1, "servers": 999},
        {"support": 0, "servers": 999, "extra": 1},
    ):
        frames[9]["arbiter_measurements"] = bad
        file.write_text(json.dumps(frames))
        with pytest.raises(ValueError, match="complete, matching"):
            compare_arbiters(file, model)
    assert len(endpoint.calls) == 7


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
    assert report["recorded_arbiter_measurements"] is None
    assert [row["measurements"] for row in report["plan"]] == [{}, report["limits"]]
    assert [row["first_revision"] for row in report["plan"]] == ["support", "support"]
    assert report["plan"][0]["input_chars"] < report["plan"][1]["input_chars"]
    assert report["revisions"] == {"support": 14, "servers": 17}
    assert report["first_team_excess_step"] == 6
    assert report["proposal_min"] == 12
    assert report["revision_min"] == 14
    assert report["stage_path"] == dict(
        proposal_min="exact", revision_min="over", decision="over"
    )
    assert report["recorded_capacity_delta"] == 2
    assert report["recorded_trace"] == [
        dict(step=step, stage=stage, actor=actor, count=count, limit=limit, delta=delta)
        for step, stage, actor, count, limit, delta in (
            (3, "propose", "support", 12, 12, 0),
            (5, "propose", "servers", 20, 25, -5),
            (6, "critique", "support", 14, 12, 2),
            (7, "critique", "servers", 16, 25, -9),
            (8, "revise", "support", 14, 12, 2),
            (9, "revise", "servers", 17, 25, -8),
            (10, "synthesize", "arbiter", 14, 12, 2),
        )
    ]


def test_error_on_recorded_final_count_is_not_a_completed_decision(endpoint):
    trace = compare_arbiters(SAMPLE)["recorded_trace"]
    model = PilotModel("local", endpoint.origin, "fixture")

    def reply(call):
        count = trace[(call - 1) % len(trace)]["count"]
        message = {"content": json.dumps({"count": count})}
        response = {"choices": [{"message": message}]}
        if call == len(trace):
            response["error"] = {"message": "discard-me"}
        endpoint.raw_reply = json.dumps(response).encode()
        return ()

    endpoint.reply_headers = reply
    partial, complete = [], []
    with pytest.raises(ProviderError) as exc:
        session(12, 25, partial.append, model=model)
    assert exc.value.stage == "synthesize" and exc.value.reason == "invalid"
    assert partial[-1]["stage"] == "revise"
    assert "discard-me" not in json.dumps(partial)
    session(12, 25, complete.append, model=model)
    assert len(endpoint.calls) == 14
    assert partial == complete[:-2]
    assert complete[-2]["text"] == "Invite 14 users."
    assert complete[-1]["stage"] == "saved"


@pytest.mark.parametrize(
    "counts,first,delta",
    [
        ([9, 0, 9, 0, 9, 0, 1], None, 1),
        ([9, 1, 9, 0, 9, 0, 0], 5, 0),
        ([9, 0, 9, 0, 9, 1, 0], 9, 0),
        ([10, 1, 9, 0, 9, 0, 999], 3, 999),
    ],
)
def test_trace_compares_each_speaker_to_own_limit(tmp_path, counts, first, delta):
    events = []
    session(9, 0, events.append, model=RecordedModel("local", counts))
    path = tmp_path / "pilot.json"
    path.write_text(json.dumps(events), encoding="utf8")
    report = compare_arbiters(path)
    assert report["first_team_excess_step"] == first
    assert report["recorded_capacity_delta"] == delta
    assert report["proposal_min"] == min(counts[:2])
    assert report["revision_min"] == min(counts[4:6])
    assert [e["count"] for e in report["recorded_trace"]] == counts
    assert report["model_requests"] == 0


@pytest.mark.parametrize("reverse", [False, True])
def test_only_arbitration_reaches_local_endpoint(endpoint, reverse):
    endpoint.replies = ['{"count":10}', '{"count":15}']
    model = PilotModel("local", endpoint.origin, "fixture")
    result = compare_arbiters(SAMPLE, model, measurements_first=reverse)
    assert result["model_requests"] == len(endpoint.calls) == 2
    assert result["recorded_trace"] == compare_arbiters(SAMPLE)["recorded_trace"]
    assert result["recorded_capacity_delta"] == 2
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


def test_recording_encoding_and_structure_before_temporary_storage(
    tmp_path, monkeypatch, mistyped_recordings
):
    raw = SAMPLE.read_bytes()
    file = tmp_path / "recording.json"
    file.write_bytes(b"\xef\xbb\xbf" + raw)
    assert compare_arbiters(file) == compare_arbiters(SAMPLE)

    storage = Mock(side_effect=AssertionError)
    monkeypatch.setattr("brainhouse.session.TemporaryDirectory", storage)
    frames = json.loads(raw)
    node = frames[-1]["memory"]["support"]["nodes"][-1]
    node["text"] = json.dumps(dict(json.loads(node["text"]), selected_receipt="discard-me"))
    nested = json.dumps(frames).encode()
    for invalid in (
        raw.decode().encode("utf-16"),
        raw.decode().encode("utf-32"),
        raw.replace(b"Pilot", b"Pi\xfflot", 1),
        raw.replace(b'"id": 1,', b'"id": 1000,', 1),
        raw.replace(b'"id": 1,', b'"id": NaN,', 1),
        raw.replace(b'"id": 1,', b'"id": Infinity,', 1),
        raw.replace(b'"id": 1,', b'"id": -1,', 1),
        raw.replace(b'"id": 1,', b'"id": 1.0000000000000001,', 1),
        raw.replace(b'"seq": 1,', b'"seq": true,', 1),
        raw.replace(b'"schema": 1', b'"schema": 1, "other": "discard-me"', 1),
        raw.replace(b'"score":', b'"extra":true,"score":', 1),
        raw.replace(b'"energy":', b'"internal":true,"energy":', 1),
        raw.replace(b"I propose ", b"discard-me ", 1),
        nested,
        *mistyped_recordings,
    ):
        assert invalid != raw
        file.write_bytes(invalid)
        with pytest.raises(ValueError, match="complete, matching") as error:
            compare_arbiters(file)
        assert "discard-me" not in str(error.value)
    storage.assert_not_called()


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
        with pytest.raises(ValueError, match="complete, matching"):
            compare_arbiters(file, provider, check_order=True)
        with pytest.raises(ValueError, match="complete, matching"):
            compare_arbiters(file, provider, check_order=True, repeat_order=True)
    provider.count.assert_not_called()


@pytest.mark.parametrize("measured_first", [True, False])
def test_order_check_changes_only_revision_order(endpoint, monkeypatch, capsys, measured_first):
    monkeypatch.setenv("BRAINHOUSE_ORIGIN", endpoint.origin)
    monkeypatch.setenv("BRAINHOUSE_MODEL", "fixture")
    endpoint.replies = ['{"count":14}', '{"count":12}', '{"count":17}', '{"count":12}']
    flags = ["--measurements-first"] if measured_first else []
    main(["--compare-arbiters", str(SAMPLE), "--check-order", *flags])
    offline = json.loads(capsys.readouterr().out)
    assert offline["answers_differ"] == {"revisions_only": None, "with_measurements": None}
    assert offline["model_requests"] == 0 and not endpoint.calls and not offline["attempts"]
    assert offline["recorded_arbiter_measurements"] is None
    main(["--local", "--compare-arbiters", str(SAMPLE), "--check-order", *flags])
    report = json.loads(capsys.readouterr().out)
    assert report["model_requests"] == len(endpoint.calls) == 4
    first, second = "revisions_only", "with_measurements"
    if measured_first:
        first, second = second, first
    attempts = report["attempts"]
    assert [a["variant"] for a in attempts] == [first, second, first, second]
    assert report["answers_differ"] == {first: True, second: False}
    assert [a["capacity_delta"] for a in attempts] == [2, 0, 5, 0]
    assert [a["first_revision"] for a in attempts] == [
        "support",
        "servers",
        "servers",
        "support",
    ]
    normalized = []
    assert report["plan"] == offline["plan"]
    for info, entry, (_, _, body) in zip(
        offline["plan"], attempts, endpoint.calls, strict=True
    ):
        assert (
            info["input_chars"]
            == entry["input_chars"]
            == sum(len(m["content"]) for m in body["messages"])
        )
        assert info["first_revision"] == entry["first_revision"]
        assert info["variant"] == entry["variant"]
        assert info["measurements"] == (
            report["limits"] if entry["variant"] == "with_measurements" else {}
        )
        system, user = body["messages"]
        lines = user["content"].splitlines()
        revisions = json.loads(lines[2])
        assert next(iter(revisions)) == entry["first_revision"]
        assert "14 invitations" in revisions["support"]
        assert "17 invitations" in revisions["servers"]
        if entry["variant"] == "with_measurements":
            assert lines[4:] == ["support: 12", "servers: 25"]
        else:
            assert len(lines) == 3
        normalized.append((system, lines[:2], revisions))
    assert all(item == normalized[0] for item in normalized)
    assert endpoint.origin not in str(report) and "invitations" not in str(report)


@pytest.mark.parametrize("alternating", [True, False])
def test_order_check_separates_alternating_counts_from_first_choice(alternating):
    def answer(stage, prompt):
        first = next(iter(json.loads(prompt.splitlines()[2])))
        choose_support = model.count.call_count % 2 if alternating else first == "support"
        return 14 if choose_support else 17

    model = Mock(mode="local")
    model.count.side_effect = answer
    blocks = []
    for measured_first in (False, True):
        report = compare_arbiters(
            SAMPLE, model, measurements_first=measured_first, check_order=True
        )
        assert list(report["answers_differ"].values()) == [not alternating] * 2
        blocks.append([(a["variant"], a["first_revision"]) for a in report["attempts"]])
    assert blocks[0] == blocks[1][::-1]
    assert model.count.call_count == 8


def test_order_check_never_scores_a_failed_pair_as_equal(endpoint):
    model = PilotModel("local", endpoint.origin, "fixture")
    endpoint.replies = ["discard-me", '{"count":0}', '{"count":14}', '{"count":0}']
    report = compare_arbiters(SAMPLE, model, check_order=True)
    assert report["answers_differ"] == {"revisions_only": None, "with_measurements": False}
    assert len(endpoint.calls) == 4
    assert report["attempts"][0]["error"] == "invalid"
    assert "discard-me" not in str(report)


@pytest.mark.parametrize("args", [[], ["--local"], ["--compare-reviews", str(SAMPLE)]])
@pytest.mark.parametrize("flag", ["--check-order", "--measurements-first"])
def test_order_flags_require_arbitration_comparison(args, flag, monkeypatch):
    configured = Mock()
    monkeypatch.setattr(PilotModel, "configured", configured)
    with pytest.raises(SystemExit) as error:
        main([flag, *args])
    assert error.value.code == 2
    configured.assert_not_called()


@pytest.mark.parametrize("arm", ["council-memory", "council-context"])
def test_offline_council_is_stable_when_speakers_swap(arm, monkeypatch):
    from brainhouse.experiment import CASES, Trial

    for limits in CASES:
        trial = Trial(arm, None)
        normal = trial.run(*limits)
        prepare = trial._prepare
        with monkeypatch.context() as patch:
            patch.setattr(trial, "_prepare", lambda *args, build=prepare: build(*args)[::-1])
            swapped = trial.run(*limits)
        assert normal["error"] is swapped["error"] is None
        for stage in ("propose", "revise"):
            assert list(normal["positions"][stage]) == ["support", "servers"]
            assert list(swapped["positions"][stage]) == ["servers", "support"]
        assert normal["positions"] == swapped["positions"]
        assert normal["answer"] == swapped["answer"] == min(limits)


@pytest.mark.parametrize("measured_first", [False, True])
def test_order_repeats_match_offline_plan_and_isolate_alternation(
    endpoint, monkeypatch, capsys, measured_first
):
    monkeypatch.setenv("BRAINHOUSE_ORIGIN", endpoint.origin)
    monkeypatch.setenv("BRAINHOUSE_MODEL", "fixture")
    flags = ["--compare-arbiters", str(SAMPLE), "--check-order", "--repeat-order"]
    if measured_first:
        flags.append("--measurements-first")
    main(flags)
    offline = json.loads(capsys.readouterr().out)
    assert offline["model_requests"] == 0 and not endpoint.calls and not offline["attempts"]
    assert len(offline["plan"]) == 8
    for values in offline["order_sensitivity"].values():
        assert values["servers_first_minus_support_first"] == [None, None]
        assert values["repeat_change"] == {"support": None, "servers": None}
    endpoint.replies = [json.dumps({"count": n}) for n in [14, 17] * 4]
    main(["--local", *flags])
    report = json.loads(capsys.readouterr().out)
    assert report["plan"] == offline["plan"]
    assert report["model_requests"] == len(endpoint.calls) == 8
    assert "answers_differ" not in report
    messages = [call[2]["messages"] for call in endpoint.calls]
    assert messages[:4] == messages[4:][::-1]
    assert len({json.dumps(m) for m in messages}) == 4
    for index, (entry, info) in enumerate(zip(report["attempts"], report["plan"], strict=True)):
        assert info["repeat"] == index // 4 + 1
        assert all(
            info[k] == entry[k] for k in ("variant", "first_revision", "repeat", "input_chars")
        )
    for variant, values in report["order_sensitivity"].items():
        delta = 3 if (variant == "with_measurements") == measured_first else -3
        assert values["servers_first_minus_support_first"] == [0, 0]
        assert values["repeat_change"] == {"support": delta, "servers": delta}
    assert endpoint.origin not in str(report) and "invitations" not in str(report)


def test_repeated_order_preserves_sign_and_only_omits_incomplete_differences(endpoint):
    endpoint.replies = ["invalid"] + [
        json.dumps({"count": n}) for n in (17, 999, 14, 14, 998, 17, 0)
    ]
    result = compare_arbiters(
        SAMPLE,
        PilotModel("local", endpoint.origin, "fixture"),
        check_order=True,
        repeat_order=True,
    )
    assert result["model_requests"] == len(endpoint.calls) == 8
    assert result["attempts"][0]["error"] == "invalid"
    assert result["order_sensitivity"] == {
        "revisions_only": dict(
            servers_first_minus_support_first=[None, 998],
            repeat_change={"support": None, "servers": -1},
        ),
        "with_measurements": dict(
            servers_first_minus_support_first=[3, 3], repeat_change={"support": 0, "servers": 0}
        ),
    }


def test_order_repeat_reports_headers_even_on_provider_rejection(endpoint):
    endpoint.status = 429
    endpoint.replies = ["discard-me"] * 8
    report = compare_arbiters(
        SAMPLE,
        PilotModel("local", endpoint.origin, "fixture"),
        check_order=True,
        repeat_order=True,
    )
    assert report["model_requests"] == len(endpoint.calls) == 8
    assert all(
        a["transport"] == "response" and a["error"] == "rejected" and a["count"] is None
        for a in report["attempts"]
    )
    assert "discard-me" not in json.dumps(report)


def test_repeat_requires_explicit_order_check(monkeypatch):
    configured = Mock()
    monkeypatch.setattr(PilotModel, "configured", configured)
    with pytest.raises(SystemExit):
        main(["--local", "--compare-arbiters", str(SAMPLE), "--repeat-order"])
    configured.assert_not_called()
    with pytest.raises(ValueError, match="check_order"):
        compare_arbiters(SAMPLE, repeat_order=True)
    with pytest.raises(TypeError, match="repeat_order"):
        compare_arbiters(SAMPLE, check_order=True, repeat_order=1)
