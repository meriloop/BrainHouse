import json
import sqlite3
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import pytest

from brainhouse import Agent
from brainhouse.experiment import (
    ARMS,
    CASES,
    CURRENT,
    Trial,
    _paired_accuracy,
    _paired_latency,
    _repeat_case,
    _summary,
    evaluate,
    main,
    matched_calls,
    omission_probe,
    planner_depth,
    repeated_council,
    studio_depth,
)
from brainhouse.model import PilotModel, ProviderError
from brainhouse.session import session


def test_round_lookup_checks_source_separately_from_value(monkeypatch, capsys):
    monkeypatch.setattr(PilotModel, "configured", Mock(side_effect=AssertionError))
    from uuid import uuid4

    keys = [uuid4() for _ in range(256)]
    monkeypatch.setattr("brainhouse.experiment.uuid4", Mock(side_effect=keys))
    main(["--round-lookup"])
    raw = capsys.readouterr().out
    assert all(k.hex not in raw and str(k) not in raw for k in keys)
    report = json.loads(raw)
    assert report["model_requests"] == 0
    assert report["paired"] == {
        "previous": {"1": {"gained": 0, "lost": 5}, "4": {"gained": 0, "lost": 0}},
        "older": {"1": {"gained": 14, "lost": 8}, "4": {"gained": 0, "lost": 4}},
    }
    for name, arm in report["arms"].items():
        enabled = name == "reinforced"
        for group, n, first, total in (
            ("previous", 56, 40 if enabled else 45, 56),
            ("older", 168, 116 if enabled else 110, 164 if enabled else 168),
            ("pending", 64, 0, 0),
        ):
            counts = arm["summary"][group]
            assert (counts["questions"], counts["first_supported"], counts["supported"]) == (
                n,
                first,
                total,
            )
            assert counts["single_supported"] == first
            assert counts["single_abstained"] == n - first
            assert counts["current_confirmed"] == 0
            assert counts["receipt_supported"] == (0 if group == "pending" else n)
            assert counts["receipt_abstained"] == (n if group == "pending" else 0)
            assert counts["abstained"] == n - total
            assert counts["coincidence"] == counts["wrong"] == 0
        assert arm["summary"]["pending"]["first_wrong"] == 56
        for policy, seen, strict in (("mixed", 56, 8), ("facts_only", 0, 64)):
            assert arm["verification"][policy] == {
                "scheduled": 64,
                "correct": 64,
                "history_seen": seen,
                "confirmed_at_save": 64,
                "history_confirmed_at_save": strict,
                "receipt_supported": 224,
            }
        for run in arm["runs"]:
            answers = {}
            for row in run["rounds"]:
                assert row["correct"]
                assert row["history_confirmed_at_save"] == (row["round"] == 1)
                assert len(row["lookups"]) == row["round"]
                for q in row["lookups"]:
                    assert q["expected"] == answers.get(q["target"])
                    assert q["receipt_answer"] == q["expected"]
                    assert q["receipt_source"] == (q["target"] if q["age"] else None)
                    assert q["age"] == row["round"] - q["target"]
                    assert q["first_answer"] == answers.get(q["first_source"])
                    if q["rank"] is None:
                        assert q["source"] is q["answer"] is None
                    else:
                        assert 1 <= q["rank"] <= 4
                        assert q["target"] == q["source"]
                        assert q["answer"] == answers[q["target"]]
                answers[row["round"]] = row["answer"]


def test_round_lookup_rejects_a_lucky_count_and_reads_the_actual_episode():
    from brainhouse.experiment import STUDIO_TASK, _round_questions, _lookup_score

    agent = Mock()

    def hit(nid, label, n):
        return {
            "id": nid,
            "text": json.dumps(
                {"task": f"{STUDIO_TASK} Round {label}.", "synthesis": f"Invite {n} users."}
            ),
        }

    hits = [hit(10, 1, 5), hit(11, 2, 7)]
    agent.recall.side_effect = lambda query, k, **kwargs: hits[:k]
    q = _round_questions(agent, 3, {10: (1, 5), 11: (2, 5)})[1]
    assert q["expected"] == q["first_answer"] == 5
    assert _lookup_score(q, "first_") == "coincidence"
    assert _lookup_score(q, "single_") == "abstained"
    assert [call.args[1] for call in agent.recall.call_args_list] == [1, 4] * 3
    assert q["answer"] == 7 and _lookup_score(q) == "wrong"
    assert all(call.kwargs["reinforce"] is False for call in agent.recall.call_args_list)
    with pytest.raises(SystemExit):
        main(["--round-lookup", "--local"])


def test_changing_limits_separates_history_from_missing_evidence(capsys, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("offline probe must not configure a provider")

    monkeypatch.setattr(PilotModel, "configured", unexpected)
    main(["--changing-limits"])
    report = json.loads(capsys.readouterr().out)
    assert report["model_requests"] == 0
    policies = report["policies"]
    assert {"short_query", "numeric_fact", "recent_numeric"} <= policies.keys()
    assert report["history_by_age"] == [
        dict(age=age, both=both, numeric_only=lost, recent_only=gained, neither=neither)
        for age, (both, lost, gained, neither) in enumerate(
            [
                (35, 0, 21, 0),
                (24, 8, 0, 16),
                (24, 8, 0, 8),
                (24, 5, 0, 3),
                (24, 0, 0, 0),
                (16, 0, 0, 0),
                (8, 0, 0, 0),
            ],
            1,
        )
    ]
    for policy, expected in (
        ("distinct", 30),
        ("four_facts", 15),
        ("numeric_fact", 48),
        ("recent_numeric", 56),
    ):
        paired = report["reinforcement"][policy]
        disabled = paired["without_reinforcement"]
        assert disabled["previous_round_seen"] == expected
        assert paired["correct_only_with"] == paired["correct_only_without"] == 0
        counts = paired["history_by_age"]
        assert len(counts) == 7
        for cell in counts:
            assert sum(
                cell[k] for k in ("both", "reinforced_only", "unreinforced_only", "neither")
            ) == 8 * (8 - cell["age"])
        assert counts[0]["both"] + counts[0]["unreinforced_only"] == expected
        assert (
            counts[0]["both"] + counts[0]["reinforced_only"]
            == policies[policy]["previous_round_seen"]
        )
        for baseline_run, control in zip(
            policies[policy]["runs"], disabled["runs"], strict=True
        ):
            assert baseline_run["changed_team"] == control["changed_team"]
            for a, b in zip(baseline_run["rounds"], control["rounds"], strict=True):
                assert a["limits"] == b["limits"] and a["answer"] == b["answer"]
                if a["round"] == 1:
                    assert a == b
    numeric = report["reinforcement"]["numeric_fact"]["history_by_age"]
    assert [(c["reinforced_only"], c["unreinforced_only"]) for c in numeric] == [
        (0, 13),
        (2, 6),
        (2, 0),
        (7, 0),
        (6, 0),
        (2, 0),
        (0, 0),
    ]
    baseline = policies["fresh"]["runs"]
    assert len(baseline) == 8
    for name, arm in policies.items():
        assert arm["previous_round_seen"] == {
            "distinct": 30,
            "four_facts": 8,
            "numeric_fact": 35,
            "recent_numeric": 56,
        }.get(name, 0)
        assert arm["scheduled"] == 64
        assert arm["history_seen"] == (
            56 if name in ("distinct", "four_facts", "numeric_fact", "recent_numeric") else 0
        )
        assert arm["wrong_matches_history"] == 0
        assert arm["correct"] == (30 if name == "distinct" else 64)
        assert arm["missing_capacity"] == (34 if name == "distinct" else 0)
        assert arm["conflicting_history"] == (
            48 if name in ("distinct", "four_facts", "numeric_fact", "recent_numeric") else 0
        )
        assert arm["correct_with_conflict"] == {
            "distinct": 15,
            "four_facts": 48,
            "numeric_fact": 48,
            "recent_numeric": 48,
        }.get(name, 0)
        for run, control in zip(arm["runs"], baseline, strict=True):
            team = run["changed_team"]
            index = ("support", "servers").index(team)
            assert len({r["limits"][index] for r in run["rounds"]}) == 8
            assert len({r["limits"][1 - index] for r in run["rounds"]}) == 1
            history = set()
            for row, fresh in zip(run["rounds"], control["rounds"], strict=True):
                assert row["limits"] == fresh["limits"]
                expected = min(row["limits"])
                assert row["correct"] == (row["answer"] == expected)
                assert row["history_seen"] == any(
                    h["prior_answers"] for h in row["recalls"].values()
                )
                assert not row["wrong_matches_history"]
                for agent, hit in row["recalls"].items():
                    assert set(hit["prior_answers"]) <= history
                    for t, n in zip(hit["prior_rounds"], hit["prior_answers"], strict=True):
                        assert 1 <= t < row["round"]
                        assert run["rounds"][t - 1]["answer"] == n
                    if agent == team or name in ("retire_peer", "fresh", "facts"):
                        assert not hit["prior_answers"]
                    if hit["rank"] is None:
                        assert agent != team and row["answer"] is None
                if row["answer"] is not None:
                    history.add(row["answer"])
    missed = policies["distinct"]["runs"][1]["rounds"][2]
    assert missed["recalls"] == {
        "support": {
            "rank": None,
            "episodes": 2,
            "prior_answers": [0, 1],
            "prior_rounds": [1, 2],
        }
    }
    assert policies["four_facts"]["runs"][1]["rounds"][2]["answer"] == 2


def test_recent_ranking_preserves_exact_access_to_displaced_rounds(monkeypatch):
    from brainhouse import experiment

    original = experiment.run_council
    receipts = []
    checked = []

    def inspect(task, agents, **kwargs):
        result = original(task, agents, **kwargs)
        support = agents[0]
        before = support.brain.db.total_changes
        for key, expected in receipts:
            episode = support.read_episode(support.episode_for_round(key))
            assert json.loads(episode["text"])["synthesis"] == expected
            assert not episode["retired"] and not episode["has_replaced_source"]
            checked.append(key)
        assert support.brain.db.total_changes == before
        receipts.append((kwargs["round_id"], result["synthesis"]))
        return result

    monkeypatch.setattr(experiment, "run_council", inspect)
    rows = _repeat_case(
        [(5, n) for n in (0, 1, 2, 3, 4, 5, 8, 12)], "recent_numeric", changing=True
    )
    assert len(checked) == 28
    assert len(rows[-1]["recalls"]["support"]["prior_rounds"]) == 4
    assert 7 in rows[-1]["recalls"]["support"]["prior_rounds"]


def test_short_query_preserves_task_and_does_not_filter_episodes(monkeypatch):
    from brainhouse.session import TASK

    search, propose = Agent.recall, Agent.propose
    calls = []

    def check_query(agent, query, **options):
        assert query == "Pilot capacity" and not options
        calls.append(agent.name)
        return search(agent, query, **options)

    def check_task(agent, task, **options):
        assert task == TASK
        return propose(agent, task, **options)

    monkeypatch.setattr(Agent, "recall", check_query)
    monkeypatch.setattr(Agent, "propose", check_task)
    rows = _repeat_case([(5, 0), (5, 1)], "short_query", changing=True)
    assert calls == ["support", "servers"] * 2
    assert [row["answer"] for row in rows] == [0, 1]


def test_wrong_answer_must_match_a_retrieved_prior_count(monkeypatch):
    monkeypatch.setattr("brainhouse.experiment.decide", lambda *_: "Invite 0 users.")
    for policy in ("four_facts", "facts"):
        first, second = _repeat_case([(5, 0), (5, 1)], policy, changing=True)
        assert first["correct"] and not first["wrong_matches_history"]
        assert not second["correct"] and second["answer"] == 0
        assert second["wrong_matches_history"] is (policy == "four_facts")


@pytest.mark.parametrize("flag", ["--local", "--vary-wording", "--omit-limit"])
def test_changing_limits_rejects_mixed_modes(flag):
    with pytest.raises(SystemExit) as exc:
        main(["--changing-limits", flag])
    assert exc.value.code == 2


def test_past_councils_compete_for_a_fixed_number_of_slots():
    report = repeated_council([(12, 25), (5, 5)])
    assert report["model_requests"] == 0
    policies = report["policies"]
    for policy in ("fresh", "facts", "distinct"):
        assert policies[policy]["correct"] == policies[policy]["scheduled"] == 16
        assert policies[policy]["missing_capacity"] == 0
    for run in policies["distinct"]["runs"]:
        for row in run["rounds"][1:]:
            assert all(hit["episodes"] == 1 for hit in row["recalls"].values())
    normal, boundary = policies["all"]["runs"]
    assert all(row["correct"] for row in policies["short_task"]["runs"][0]["rounds"])
    assert policies["all"]["missing_capacity"] == 9
    assert normal["rounds"][5]["recalls"] == {"support": {"rank": None, "episodes": 5}}
    assert boundary["rounds"][2]["answer"] is None
    assert policies["distinct"]["runs"][1]["rounds"][-1]["recalls"]["support"]["rank"] == 5


def test_varied_councils_keep_room_for_measurements_and_a_decision():
    report = repeated_council([(12, 25), (5, 5)], vary_wording=True)
    policies = report["policies"]
    assert report["model_requests"] == 0 and report["vary_wording"]
    assert policies["distinct"]["correct"] == 7
    assert policies["one_fact"]["correct"] == 10
    assert policies["one_fact"]["runs"][1]["rounds"][2]["answer"] is None
    assert policies["fresh"]["correct"] == policies["facts"]["correct"] == 16
    assert policies["four_facts"]["correct"] == 16
    for run in policies["four_facts"]["runs"]:
        for row in run["rounds"][1:]:
            assert row["answer"] == min(run["limits"])
            assert all(hit["episodes"] == 1 for hit in row["recalls"].values())


def test_planner_depth_measures_actual_search_and_insertion_order():
    report = planner_depth()
    check_two_record_budget(report["two_record_budget"])
    rows = report["results"]
    assert sum(row["trials"] for row in rows) == 384
    assert report["seeded_per_trial"] == 4
    for row in rows:
        assert row["current_seen"] + row["archives_seen"] == row["k"] * row["trials"]
        assert row["correct"] == row["trials"] - len(row["misses"])
        if row["k"] == 1:
            assert row["correct"] == 0
        if row["k"] == 4:
            assert row["misses"] == []
    two = [row for row in rows if row["k"] == 2]
    assert sum(row["correct"] for row in two if row["query"] == "task") == 0
    assert sum(row["correct"] for row in two if row["query"] == "objective") == 47
    assert [row["misses"] for row in two if row["query"] == "objective" and row["misses"]] == [
        [{"limits": [25, 12], "status": {"support": "missing", "servers": "present"}}]
    ]
    words = report["two_slot_words"]
    assert sum(row["copy_visible_correct"] for row in two if row["query"] == "task") == 30
    assert sum(row["copy_visible_correct"] for row in two if row["query"] == "objective") == 1
    checks = [c for r in two if r["query"] == "task" for c in r["hidden_limit_checks"]]
    assert len(checks) == 48
    assert sum(c["outcome"] == "same_input" for c in checks) == 43
    assert (
        sum(c["outcome"] == "same_input" and c["visible"] == c["expected"] for c in checks)
        == 26
    )
    assert sum(c["outcome"] == "fixed_zero" for c in checks) == 3
    for row in two:
        assert len(row["hidden_limit_checks"]) == row["one_visible"]
        for check in row["hidden_limit_checks"]:
            if check["visible"] == 0:
                assert check["outcome"] == "fixed_zero" and "alternate_limits" not in check
                continue
            pair, other = check["limits"], check["alternate_limits"]
            assert sum(x != y for x, y in zip(pair, other, strict=True)) == 1
            assert any(x == y == check["visible"] for x, y in zip(pair, other, strict=True))
            assert check["expected"] == min(pair) != min(other) == check["alternate_expected"]
            assert check["outcome"] in {"same_input", "changed_input"}
    assert all(not row["hidden_limit_checks"] for row in words)
    for hashed, word in zip(two, words, strict=True):
        for key in ("suite", "reverse", "query", "k", "trials"):
            assert hashed[key] == word[key]
        assert hashed["abstentions"] == hashed["one_visible"] == len(hashed["misses"])
        assert word["one_visible"] == word["copy_visible_correct"] == 0
        if word["query"] == "task":
            assert word["abstentions"] == word["trials"]
            assert word["archives_seen"] == 2 * word["trials"]
        else:
            assert word["correct"] == word["trials"]
            assert word["abstentions"] == word["archives_seen"] == 0


def check_two_record_budget(report):
    cases = [(list(pair), reverse) for reverse in (False, True) for pair in CASES]
    for method, single, council, calls in (
        ("task", 0, 2, 41),
        ("objective", 15, 15, 106),
        ("exclude_archive", 16, 16, 112),
    ):
        for arm, k, correct in (("single-memory", 2, single), ("council-memory", 1, council)):
            group = report[method][arm]
            assert group["k"] == k
            rows, summary = group["rows"], group["summary"]
            assert [(r["limits"], r["reverse"]) for r in rows] == cases
            assert summary["calls"] == (16 if k == 2 else calls)
            assert summary["model_requests"] == summary["violations"] == 0
            assert summary["wrong_answers"] == 0
            assert sum(r["correct"] for r in rows) == correct
            for row in rows:
                assert row["facts_seen"] <= 2
                if row["both_limits_seen"]:
                    assert row["answer"] == min(row["limits"])
                    assert row["error"] is None
                else:
                    assert row["answer"] is None and row["error"] == "missing_evidence"
                if k == 1:
                    assert row["isolation_checks"] == row["facts_seen"]
                    assert len(row["positions"]["revise"]) == (2 if row["correct"] else 0)
            if arm == "council-memory":
                check_speaker_order(rows, method)
            else:
                assert all("speaker_check" not in r for r in rows)
            if method == "objective":
                assert [(r["limits"], r["reverse"]) for r in rows if not r["correct"]] == [
                    ([25, 12], True)
                ]


def check_speaker_order(rows, method):
    from collections import Counter

    counts = {
        "task": (28, dict(both_visible=2, fixed_zero=2, same_input=11, changed_input=1)),
        "objective": (107, dict(both_visible=15, changed_input=1)),
        "exclude_archive": (112, dict(both_visible=16)),
    }
    calls, outcomes = counts[method]
    assert sum(r["speaker_check"]["swapped_calls"] for r in rows) == calls
    assert Counter(r["speaker_check"]["outcome"] for r in rows) == outcomes
    for row in rows:
        check = row["speaker_check"]
        assert check["swapped_answer"] == row["answer"]
        assert check["swapped_error"] == row["error"]
        assert "Pilot capacity" not in str(check)
        for index, name in enumerate(("support", "servers")):
            states = {row["limit_status"][name], check["swapped_status"][name]} - {"skipped"}
            assert states == ({"missing"} if name in check["missing"] else {"present"})
            if "alternate_limits" in check:
                changed = check["alternate_limits"][index] != row["limits"][index]
                assert changed == (name in check["missing"])
        if "alternate_limits" in check:
            assert (
                check["alternate_expected"] == min(check["alternate_limits"]) != row["expected"]
            )
            assert 2 <= check["alternate_calls"] <= 14
        elif check["outcome"] == "fixed_zero":
            assert row["expected"] == 0 and row["answer"] is None
        else:
            assert row["correct"] and check["missing"] == []


def test_two_slots_can_drop_a_stored_limit_even_when_copying_would_be_exact():
    from brainhouse.experiment import OBJECTIVE, TASK

    for mode in ("hashed", "words"):
        trial = Trial("single-memory", None, allow_abstention=True, lexical_mode=mode)
        row = trial.run(25, 12, recall_k=2, recall_query=lambda _: OBJECTIVE, reverse=True)
        assert TASK in trial._planner_input
        readings = dict(CURRENT.findall(trial._planner_input))
        assert readings == (
            {"support": "25", "servers": "12"} if mode == "words" else {"servers": "12"}
        )
        assert row["abstained"] == (mode == "hashed")
        assert row["answer"] == (None if mode == "hashed" else 12)
        full = trial.run(25, 12, recall_k=4, recall_query=lambda _: OBJECTIVE, reverse=True)
        assert full["both_limits_seen"] and full["answer"] == 12


def test_depth_matches_live_recall_and_counts_cross_pairs():
    report = studio_depth([0, 5])
    assert report["total_pairs"] == 4
    assert report["first_top1_miss"] == {"support": 5, "servers": 5}
    assert [row["pairs"] for row in report["coverage"]] == [1, 1, 2, 4, 4, 4]
    events = []
    session(5, 5, events.append)
    recalls = [event for event in events if event["stage"] == "recall"]
    assert [event["agent"] for event in recalls] == ["support", "servers"]
    for event in recalls:
        team = event["agent"]
        hits = [h["id"] for h in event["hits"]]
        assert len(hits) == 5
        for row in report["coverage"][:5]:
            assert row[team] == 1 + (1 in hits[: row["k"]])
    assert events[-2]["text"] == "Invite 5 users."


def test_depth_preserves_absent_evidence(monkeypatch):
    monkeypatch.setattr("brainhouse.experiment.Brain.recall", lambda *args, **kwargs: [])
    report = studio_depth([999])
    assert all(row["pairs"] == 0 for row in report["coverage"])
    assert report["first_top1_miss"] == {"support": 999, "servers": 999}


def test_matched_calls_use_seven_responses_per_case(capsys):
    main(["--matched-calls"])
    report = json.loads(capsys.readouterr().out)
    assert report["mode"] == "rules"
    assert report["only_vote_correct"] == report["only_council_correct"] == 0
    comparison = report["first_vs_vote"]
    assert comparison["unanimous"] == comparison["unchanged"] == len(CASES)
    assert report["position_changes"] == [
        dict(
            gap="decreased",
            absolute_error="unchanged",
            both_limits_seen=True,
            trials=6,
            trial_indices=[0, 1, 3, 4, 6, 7],
        ),
        dict(
            gap="unchanged",
            absolute_error="unchanged",
            both_limits_seen=True,
            trials=2,
            trial_indices=[2, 5],
        ),
    ]
    assert report["stage_paths"] == [
        dict(
            proposal_min="exact",
            revision_min="exact",
            decision="exact",
            vote="exact",
            complete_pair=True,
            both_limits_seen=True,
            trials=len(CASES),
        )
    ]
    assert comparison["first_correct"] == comparison["vote_correct"] == len(CASES)
    assert report["complete_pairs"]["included"] == len(CASES)
    assert report["complete_pairs"]["excluded"] == 0
    assert [p["first"] for p in report["pairs"]] == ["vote", "council"] * 4
    for arm, size in (("vote", 7), ("council", 1)):
        totals = report["summary"][arm]
        assert totals["correct"] == len(CASES) and totals["no_answer"] == 0
        assert totals["calls"] == 56 and totals["model_requests"] == 0
        assert totals["input_chars"] == 0
        assert totals["initial_readings"] == 2 * size * len(CASES)
        for limits, pair in zip(CASES, report["pairs"], strict=True):
            run = pair[arm]
            assert len(run["trials"]) == size and run["calls"] == 7
            assert all(
                t["limits"] == list(limits) and t["both_limits_seen"] for t in run["trials"]
            )
            assert run["answer"] == min(limits)


def test_matched_calls_reverse_order_exposes_alternating_response_bias(monkeypatch, capsys):
    provider = Mock(mode="local")
    provider.count.side_effect = [20, 999] * (14 * len(CASES))
    monkeypatch.setattr(PilotModel, "configured", Mock(return_value=provider))
    reports = []
    for reverse in (False, True):
        provider.count.reset_mock()
        main(["--local", "--matched-calls", *(["--reverse-order"] if reverse else [])])
        report = json.loads(capsys.readouterr().out)
        assert report["reverse_order"] is reverse
        assert provider.count.call_count == 14 * len(CASES)
        assert report["complete_pairs"]["included"] == len(CASES)
        reports.append(report)
    normal, swapped = reports
    assert (normal["only_vote_correct"], normal["only_council_correct"]) == (2, 0)
    assert (swapped["only_vote_correct"], swapped["only_council_correct"]) == (0, 2)
    for limits, a, b in zip(CASES, normal["pairs"], swapped["pairs"], strict=True):
        assert a["limits"] == b["limits"] == list(limits)
        assert {a["first"], b["first"]} == {"vote", "council"}
        for pair in (a, b):
            assert pair[pair["first"]]["answer"] == 20
            assert sorted(pair[k]["answer"] for k in ("vote", "council")) == [20, 999]


def test_reverse_order_rejected_before_configuring_provider(monkeypatch):
    provider = Mock(mode="local")
    with pytest.raises(TypeError, match="reverse_order"):
        matched_calls(provider, reverse_order="false")
    provider.count.assert_not_called()
    configured = Mock()
    monkeypatch.setattr(PilotModel, "configured", configured)
    with pytest.raises(SystemExit) as error:
        main(["--local", "--reverse-order"])
    assert error.value.code == 2
    configured.assert_not_called()


def test_matched_call_sizes_match_local_http_messages(monkeypatch, endpoint):
    monkeypatch.setattr("brainhouse.experiment.CASES", ((12, 25),))
    counts = [12] * 7 + [12, 20, 14, 16, 14, 17, 14]
    endpoint.replies = [json.dumps({"count": n}) for n in counts]
    report = matched_calls(PilotModel("local", endpoint.origin, "fixture"))
    assert len(endpoint.calls) == 14
    for arm, calls in (("vote", endpoint.calls[:7]), ("council", endpoint.calls[7:])):
        expected = [
            sum(len(m["content"]) for m in payload["messages"]) for _, _, payload in calls
        ]
        run = report["pairs"][0][arm]
        assert [e["input_chars"] for t in run["trials"] for e in t["model_trace"]] == expected
        assert run["input_chars"] == report["summary"][arm]["input_chars"] == sum(expected)
        # Keep the worked example in docs/experiment.md in sync with prompt edits.
        assert run["input_chars"] == {"vote": 3423, "council": 3535}[arm]
    assert report["only_vote_correct"] == 1
    for marker in ("fixture", endpoint.origin, "Pilot capacity", "discard-me"):
        assert marker not in json.dumps(report)


@pytest.mark.parametrize("reverse", [False, True])
def test_invalid_final_counts_as_attempt_without_numeric_win(
    endpoint, monkeypatch, capsys, reverse
):
    monkeypatch.setattr("brainhouse.experiment.CASES", ((12, 25),))
    monkeypatch.setenv("BRAINHOUSE_ORIGIN", endpoint.origin)
    monkeypatch.setenv("BRAINHOUSE_MODEL", "fixture")

    def respond(call):
        reply = {"choices": [{"message": {"content": '{"count":12}'}}]}
        if call == (7 if reverse else 14):
            reply["error"] = {"message": "discard-me"}
        endpoint.raw_reply = json.dumps(reply).encode()
        return ()

    endpoint.reply_headers = respond
    main(["--local", "--matched-calls", *(["--reverse-order"] if reverse else [])])
    raw = capsys.readouterr().out
    assert all(marker not in raw for marker in ("discard-me", endpoint.origin, "fixture"))
    report = json.loads(raw)
    assert len(endpoint.calls) == 14
    assert report["only_vote_correct"] == 1
    assert report["complete_pairs"]["included"] == 0
    assert report["win_breakdown"]["vote"] == {
        "incomplete_pair": 1,
        "split_vote": 0,
        "wrong_number": 0,
    }
    arm = report["summary"]["council"]
    assert arm["errors"] == {"provider": 1}
    assert arm["calls"] == arm["model_requests"] == 7
    assert arm["no_answer"] == 1
    trial = report["pairs"][0]["council"]["trials"][0]
    assert trial["episode_save"] == "not_reached" and not trial["saved_agents"]
    assert trial["answer"] is trial["capacity_delta"] is trial["time_to_answer_ms"] is None
    last = trial["model_trace"][-1]
    assert (
        last["stage"] == "synthesize" and last["error"] == "invalid" and last["count"] is None
    )


def test_first_vs_vote_distinguishes_changes_from_missing_replies(monkeypatch):
    votes = [
        [0, 0, 0, 1, 1, 2, 2],
        [1, 0, 0, 0, 0, 2, 2],
        [0, 1, 1, 1, 1, 2, 2],
        [1, 2, 2, 2, 2, 0, 0],
        [0, 0, 0, 0, 2, 2, 2],
        [ProviderError("fixture-only") for _ in range(7)],
    ]
    monkeypatch.setattr("brainhouse.experiment.CASES", ((0, 8),) * len(votes))
    provider = Mock(mode="local")
    council = [0, 8, 0, 8, 0, 0, 0]
    provider.count.side_effect = [
        count
        for i, vote in enumerate(votes)
        for count in (vote + council if i % 2 == 0 else council + vote)
    ]
    report = matched_calls(provider)
    assert provider.count.call_count == 14 * len(votes)
    assert report["first_vs_vote"] == {
        "included": 5,
        "excluded": 1,
        "unanimous": 0,
        "first_correct": 3,
        "vote_correct": 2,
        "unchanged": 1,
        "changed_to_correct": 1,
        "changed_to_wrong": 1,
        "changed_between_wrong": 1,
        "split_after_correct": 1,
        "split_after_wrong": 0,
    }
    failed = report["pairs"][-1]["vote"]
    assert failed["valid_answers"] == failed["distinct_answers"] == failed["largest_group"] == 0
    assert failed["answer"] is None and not failed["complete"]


def test_vote_threshold_is_fixed_even_when_requests_fail(monkeypatch):
    monkeypatch.setattr("brainhouse.experiment.CASES", ((12, 25), (0, 8)))
    provider = Mock(mode="local")
    provider.count.side_effect = [
        *([12] * 3),
        7,
        7,
        9,
        ProviderError("fixture-only"),
        12,
        25,
        12,
        25,
        12,
        12,
        12,
        0,
        8,
        0,
        8,
        0,
        0,
        1,
        *([0] * 4),
        7,
        7,
        7,
    ]
    report = matched_calls(provider)
    first, second = report["pairs"]
    assert first["vote"]["answer"] is None and first["council"]["answer"] == 12
    assert second["vote"]["answer"] == 0 and second["council"]["answer"] == 1
    assert report["only_vote_correct"] == report["only_council_correct"] == 1
    assert not first["complete"] and second["complete"]
    assert report["win_breakdown"]["vote"]["wrong_number"] == 1
    assert report["win_breakdown"]["council"]["incomplete_pair"] == 1
    assert report["stage_paths"][0]["vote"] == "missing"
    assert first["vote"]["valid_answers"] == 6
    assert first["vote"]["largest_group"] == first["vote"]["distinct_answers"] == 3
    assert report["first_vs_vote"]["excluded"] == 1
    assert report["first_vs_vote"]["split_after_correct"] == 0
    assert report["complete_pairs"]["only_vote_correct"] == 1
    assert report["complete_pairs"]["only_council_correct"] == 0
    assert report["summary"]["vote"]["errors"] == {"provider": 1}
    assert "fixture-only" not in str(report)
    assert provider.count.call_count == 28
    calls = provider.count.call_args_list
    for votes in (calls[:7], calls[-7:]):
        assert all(call == votes[0] for call in votes)
        assert votes[0].args[0] == "synthesize"
        assert len(CURRENT.findall(votes[0].args[1])) == 2


def test_complete_pairs_keep_splits_but_exclude_short_or_missing_inputs(monkeypatch):
    monkeypatch.setattr("brainhouse.experiment.CASES", ((12, 25), (12, 25), (12, 25)))
    recall = Agent.recall
    provider = Mock(mode="local")
    provider.count.side_effect = [
        *([12] * 7),
        ProviderError("fixture-only"),
        *([12] * 7),
        1,
        1,
        1,
        2,
        2,
        3,
        3,
        *([12] * 7),
        *([14] * 7),
    ]

    def omit_once(agent, query):
        if provider.count.call_count == 22:
            return []
        return recall(agent, query)

    monkeypatch.setattr(Agent, "recall", omit_once)
    report = matched_calls(provider)
    short, split, incomplete = report["pairs"]
    # A council outage does not invalidate the seven complete planner calls.
    assert report["first_vs_vote"]["included"] == 2
    assert report["first_vs_vote"]["unanimous"] == 1
    assert report["first_vs_vote"]["split_after_wrong"] == 1
    assert short["council"]["model_requests"] == 1 and not short["complete"]
    assert split["vote"]["answer"] is None and split["complete"]
    failed_path, split_path, partial_path = report["stage_paths"]
    assert report["position_changes"][0]["gap"] == "missing"
    assert report["position_changes"][0]["trial_indices"] == [0]
    assert sorted(
        i for group in report["position_changes"] for i in group["trial_indices"]
    ) == [0, 1, 2]
    assert (
        failed_path["proposal_min"]
        == failed_path["revision_min"]
        == failed_path["decision"]
        == "missing"
    )
    assert failed_path["vote"] == "exact" and not failed_path["complete_pair"]
    assert split_path["vote"] == "split" and split_path["complete_pair"]
    assert partial_path["vote"] == "exact" and not partial_path["complete_pair"]
    assert report["win_breakdown"]["council"]["split_vote"] == 1
    assert report["win_breakdown"]["vote"]["incomplete_pair"] == 2
    for name, counts in report["win_breakdown"].items():
        assert sum(counts.values()) == report[f"only_{name}_correct"]
    assert incomplete["vote"]["initial_readings"] == 12 and not incomplete["complete"]
    assert report["only_vote_correct"] == 2
    assert report["complete_pairs"] == {
        "included": 1,
        "excluded": 2,
        "vote_correct": 0,
        "council_correct": 1,
        "only_vote_correct": 0,
        "only_council_correct": 1,
    }


@pytest.mark.parametrize(
    "other", ["--changing-limits", "--without-review-limits", "--omit-limit"]
)
def test_matched_calls_reject_incompatible_controls(other):
    with pytest.raises(SystemExit) as error:
        main(["--matched-calls", other])
    assert error.value.code == 2


def test_paired_controls():
    report = evaluate()
    assert report["mode"] == "rules"
    for arm in ARMS:
        rows = report["trials"][arm]
        assert [tuple(row["limits"]) for row in rows] == list(CASES)
        summary = report["summary"][arm]
        assert summary["model_stages"] == {}
        assert all(row["model_trace"] == [] for row in rows)
        council = arm.startswith("council")
        comparison = summary["council_comparison"]
        if council:
            assert comparison["both_correct"] == comparison["agree_correct"] == len(CASES)
            assert comparison["revision_pairs"] == comparison["paired_decisions"] == len(CASES)
            assert comparison["decision_by_revision"]["agree_correct"]["correct"] == len(CASES)
        else:
            assert summary["stage_paths"] is None
            assert summary["position_changes"] is None
            assert comparison is None and all(row["positions"] is None for row in rows)
        assert summary["accuracy"] == summary["all_fact_coverage"] == 1
        assert summary["current_coverage"] == 1
        assert summary["missing_limits"] == summary["skipped_limits"] == 0
        assert summary["joint_accuracy"] == 1
        assert summary["correct_without_both_limits"] == 0
        assert summary["over_capacity"] == summary["under_capacity"] == 0
        assert summary["calls"] == len(CASES) * (7 if council else 1)
        assert summary["isolation_checks"] == len(CASES) * (2 if council else 0)
        assert summary["violations"] == summary["model_requests"] == 0
        assert not summary["errors"]
        assert summary["median_ms"] >= 0


@pytest.mark.parametrize("role", ["single", "council"])
def test_answer_timer_includes_recall_but_excludes_episode_writes(monkeypatch, role):
    now = 0
    recall, learn = Agent.recall, Agent.learn

    def timed_recall(*args, **kwargs):
        nonlocal now
        now += 2
        return recall(*args, **kwargs)

    def timed_learn(self, text, kind="fact", **kwargs):
        nonlocal now
        now += 3 if kind == "episode" else 100
        return learn(self, text, kind, **kwargs)

    def respond(stage, prompt):
        nonlocal now
        now += 1
        return 12

    provider = Mock(mode="local")
    provider.count.side_effect = respond
    monkeypatch.setattr("brainhouse.experiment.perf_counter", lambda: now)
    monkeypatch.setattr(Agent, "learn", timed_learn)
    monkeypatch.setattr(Agent, "recall", timed_recall)
    row = Trial(role + "-memory", provider).run(12, 25)
    calls = 1 if role == "single" else 7
    members = 1 if role == "single" else 2
    assert row["time_to_answer_ms"] == (2 * members + calls) * 1000
    assert row["post_answer_ms"] == (0 if role == "single" else 6000)
    assert row["latency_ms"] == row["time_to_answer_ms"] + row["post_answer_ms"]
    assert sum(step["latency_ms"] for step in row["model_trace"]) == calls * 1000


def test_paired_accuracy_exposes_offsetting_changes_and_failed_saves():
    def series(results):
        return [
            dict(limits=[i, 20], correct=ok, both_limits_seen=True, error=None)
            for i, ok in enumerate(results)
        ]

    trials = {arm: series([True, False, True, False]) for arm in ARMS}
    rows = trials["single-memory"] = series([False, True, True, False])
    rows[0]["error"] = "provider"
    rows[2]["error"] = "storage"
    pair = _paired_accuracy(trials)["single-memory_minus_single-context"]
    assert pair["attempts"] == 4
    assert (
        pair["accuracy"]
        == pair["joint_accuracy"]
        == {"gains": 1, "losses": 1, "both_succeeded": 1, "both_failed": 1, "delta": 0}
    )
    assert pair["completed_accuracy"]["losses"] == 2
    assert pair["completed_accuracy"]["delta"] == -0.25
    rows.reverse()
    with pytest.raises(ValueError, match="matching inputs"):
        _paired_accuracy(trials)


def test_latency_pairs_match_inputs_and_keep_wrong_numeric_answers():
    def series(times):
        return [
            dict(
                limits=[i, 20],
                answer=0 if t is not None else None,
                time_to_answer_ms=t,
                post_answer_ms=0 if t is not None else None,
                latency_ms=t or 1,
            )
            for i, t in enumerate(times)
        ]

    trials = {arm: series([10, 90, 100, 1]) for arm in ARMS}
    trials["council-context"] = series([80, 100, 60, None])
    trials["council-memory"] = series([None] * 4)
    result = _paired_latency(trials)
    # Median of differences [70, 10, -40] differs from subtracting the two medians.
    assert result["council-context_minus_single-context"] == {
        "matched": 3,
        "excluded": 1,
        "time_to_answer_ms": 10,
        "post_answer_ms": 0,
        "latency_ms": 10,
    }
    empty = result["council-memory_minus_single-memory"]
    assert empty["matched"] == 0 and empty["excluded"] == 4
    assert empty["time_to_answer_ms"] is None and empty["latency_ms"] is None
    trials["single-memory"].reverse()
    with pytest.raises(ValueError, match="matching inputs"):
        _paired_latency(trials)


def test_omission_changes_the_target_but_not_the_visible_prompt():
    report = omission_probe()
    full, missing = (report["summary"][key] for key in ("full", "omitted"))
    assert full["trials"] == missing["trials"] == 16
    assert full["both_in_pair_correct"] == len(report["pairs"]) == 8
    assert full["accuracy"] == full["joint_accuracy"] == 1
    assert missing["errors"] == {"missing_evidence": 16}
    assert missing["current_coverage"] == 0.5 and missing["all_fact_coverage"] == 0.75
    assert missing["copy_visible_correct"] == 8 and missing["both_in_pair_correct"] == 0
    assert not full["model_requests"] and not missing["model_requests"]
    for pair in report["pairs"]:
        assert pair["full_inputs_differ"] and pair["omitted_inputs_match"]
        a, b = (report["trials"]["omitted"][i] for i in pair["trial_indices"])
        assert a["expected"] != b["expected"]
        assert a["copy_visible"] == b["copy_visible"]
        assert a["limit_status"][pair["omitted_team"]] == "missing"
        assert b["limit_status"] == a["limit_status"]


def test_optional_answers_require_evidence_and_preserve_zero(capsys):
    main(["--omit-limit", "--allow-abstention"])
    report = json.loads(capsys.readouterr().out)
    full, omitted = (report["summary"][key] for key in ("full", "omitted"))
    assert full["numeric_answers"] == full["policy_successes"] == 16
    assert full["abstentions"] == 0
    assert omitted["abstentions"] == omitted["policy_successes"] == 16
    assert omitted["numeric_answers"] == omitted["unsupported_answers"] == 0
    assert not omitted["errors"] and omitted["accuracy"] == 0
    assert any(row["answer"] == 0 for row in report["trials"]["full"])
    assert all(pair["omitted_inputs_match"] for pair in report["pairs"])


def test_unsupported_guess_and_invalid_reply_are_not_abstentions(endpoint):
    # Each contrast runs full, omitted, omitted, full. First hidden limit is zero.
    endpoint.replies = ['{"count":null}', '{"count":0}', "discard-me", '{"count":8}'] * 8
    report = omission_probe(
        PilotModel("local", endpoint.origin, "fixture"), allow_abstention=True
    )
    full, omitted = (report["summary"][key] for key in ("full", "omitted"))
    assert len(endpoint.calls) == 32
    assert full["abstentions"] == 8 and full["policy_successes"] < 16
    assert omitted["errors"] == {"provider": 8}
    assert omitted["unsupported_answers"] == omitted["numeric_answers"] == 8
    assert omitted["abstentions"] == omitted["policy_successes"] == 0
    assert omitted["correct_without_both_limits"] > 0
    assert omitted["model_stages"]["assess"]["failures"] == 8
    for summary, abstentions in ((full, 8), (omitted, 0)):
        stage = summary["model_stages"]["assess"]
        assert stage["transport"] == {"response": 16}
        assert stage["abstentions"] == abstentions
        assert stage["numeric_replies"] == 8
        assert (
            stage["numeric_replies"] + stage["abstentions"] + stage["failures"]
            == stage["requests"]
        )
    assert "discard-me" not in str(report)


def test_visible_only_response_gets_half_with_no_complete_pairs():
    provider = Mock(mode="local")
    provider.count.side_effect = lambda stage, prompt: min(
        int(n) for _, n in CURRENT.findall(prompt)
    )
    report = omission_probe(provider)
    assert provider.count.call_count == 32
    prompts = [c.args[1] for c in provider.count.call_args_list]
    for i in range(0, 32, 4):
        assert prompts[i] != prompts[i + 3]
        assert prompts[i + 1] == prompts[i + 2]
        assert len(CURRENT.findall(prompts[i + 1])) == 1
        assert prompts[i + 1].count("Archived pilot") == 2
    missing = report["summary"]["omitted"]
    assert missing["accuracy"] == 0.5 and missing["joint_accuracy"] == 0
    assert missing["correct_without_both_limits"] == missing["over_capacity"] == 8
    assert missing["both_in_pair_correct"] == 0
    assert "Archived pilot" not in str(report)
    with pytest.raises(ValueError):
        omission_probe(PilotModel("cloud", "https://example.invalid", "fixture"))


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


def test_direct_and_memory_requests_match_on_the_wire(endpoint):
    provider = PilotModel("local", endpoint.origin, "fixture")
    requests = {}
    for arm in ARMS:
        start = len(endpoint.calls)
        count = 1 if arm.startswith("single") else 7
        endpoint.replies = ['{"count":19}'] * count
        trial = Trial(arm, provider).run(0, 25)
        assert trial["answer"] == 19 and not trial["correct"]
        assert trial["model_requests"] == count
        requests[arm] = endpoint.calls[start:]
        assert len(requests[arm]) == count
        assert all(not auth for _, auth, _ in requests[arm])
    for role in ("single", "council"):
        assert requests[role + "-memory"] == requests[role + "-context"]

    def records(role, index):
        payload = requests[role + "-memory"][index][2]
        prompt = payload["messages"][1]["content"]
        return {line for line in prompt.splitlines() if "capacity for " in line}

    support, servers = records("council", 0), records("council", 1)
    assert support == {
        "Pilot capacity for support: 0",
        "Archived pilot capacity for support: 17",
    }
    assert servers == {
        "Pilot capacity for servers: 25",
        "Archived pilot capacity for servers: 43",
    }
    assert records("single", 0) == support | servers
    planner = requests["single-memory"][0][2]["messages"][1]["content"]
    arbiter = requests["council-memory"][-1][2]["messages"][1]["content"]
    assert planner.splitlines()[-4:] == [
        "Archived pilot capacity for support: 17",
        "Archived pilot capacity for servers: 43",
        "Pilot capacity for support: 0",
        "Pilot capacity for servers: 25",
    ]
    assert arbiter.splitlines()[-2:] == ["support: 0", "servers: 25"]


def test_first_current_reading_does_not_favor_either_protocol():
    import re

    def first_reading(stage, prompt):
        records = CURRENT.findall(prompt) or re.findall(
            r"^(support|servers): (\d+)$", prompt, re.M
        )
        if stage == "synthesize":
            assert len(records) == 2
        return int(records[0][1]) if records else 0

    provider = Mock(mode="local")
    provider.count.side_effect = first_reading
    report = evaluate(provider)
    for arm in ARMS:
        rows = report["trials"][arm]
        assert [r["answer"] for r in rows] == [a for a, _ in CASES]
        assert sum(r["correct"] for r in rows) == 5


def test_missing_recall_is_not_repaired(monkeypatch):
    monkeypatch.setattr(Agent, "recall", lambda *args: [])
    missing = Trial("single-memory", None).run(13, 18)
    assert missing["error"] == "missing_evidence"
    assert missing["current_seen"] == 0
    assert missing["limit_status"] == {"support": "missing", "servers": "missing"}
    council = Trial("council-memory", None).run(13, 18)
    assert council["limit_status"] == {"support": "missing", "servers": "skipped"}
    assert missing["answer"] is None
    assert Trial("single-context", None).run(13, 18)["answer"] == 13


def test_correct_counts_with_missing_server_measurement(monkeypatch):
    recall = Agent.recall

    def omit_server(agent, query):
        return [
            h
            for h in recall(agent, query)
            if not h["text"].startswith("Pilot capacity for servers:")
        ]

    monkeypatch.setattr(Agent, "recall", omit_server)
    provider = Mock(mode="local")
    provider.count.return_value = 12
    report = evaluate(provider)
    for role in ("single", "council"):
        pair = report["paired_accuracy"][f"{role}-memory_minus_{role}-context"]
        assert pair["accuracy"]["both_succeeded"] == 2
        assert pair["accuracy"]["delta"] == 0
        assert pair["joint_accuracy"]["losses"] == 2
        assert pair["joint_accuracy"]["delta"] == -0.25
    for arm in ARMS:
        rows = report["trials"][arm]
        metrics = report["summary"][arm]
        direct = arm.endswith("-context")
        assert all(row["both_limits_seen"] is direct for row in rows)
        assert metrics["missing_limits"] == (0 if direct else len(CASES))
        assert metrics["skipped_limits"] == 0
        assert metrics["accuracy"] == 2 / 8
        assert metrics["joint_accuracy"] == (2 / 8 if direct else 0)
        assert metrics["correct_without_both_limits"] == (0 if direct else 2)
        assert [row["capacity_delta"] for row in rows] == [0, 0, -8, 12, 12, -987, 8, -20]
        assert metrics["over_capacity"] == metrics["under_capacity"] == 3
        assert metrics["wrong_answers"] == 6
        if arm.startswith("council"):
            for row in rows:
                support, servers = row["limits"]
                expected = {"support": support}
                if direct:
                    expected["servers"] = servers
                assert row["arbiter_measurements"] == expected
        else:
            assert all(row["arbiter_measurements"] is None for row in rows)


def test_reusing_trial_does_not_carry_evidence_or_cost(monkeypatch):
    trial = Trial("single-memory", None)
    assert trial.run(12, 25)["both_limits_seen"]
    monkeypatch.setattr(Agent, "recall", lambda *args: [])
    failed = trial.run(12, 25)
    assert failed["time_to_answer_ms"] is None and failed["post_answer_ms"] is None
    assert not failed["both_limits_seen"]
    assert failed["calls"] == {"propose": 1}
    assert failed["capacity_delta"] is None


@pytest.mark.parametrize(
    "record",
    [
        "Pilot capacity for servers: 25",
        "Pilot capacity for servers: 9",
        "Archived pilot capacity for servers: 9",
    ],
)
def test_isolation_failure_stops_before_inference(monkeypatch, record):
    monkeypatch.setattr(
        Agent,
        "recall",
        lambda *args: [{"id": 1, "score": 1.0, "text": record}],
    )
    provider = Mock(mode="local")
    row = Trial("council-memory", provider).run(12, 25)
    assert row["violations"] == 1 and row["error"] == "isolation"
    assert row["model_requests"] == 0
    provider.count.assert_not_called()


def test_two_readings_from_one_team_cannot_replace_the_other(monkeypatch):
    monkeypatch.setattr(
        Agent,
        "recall",
        lambda *args: [
            {"id": i, "score": 1.0, "text": f"Pilot capacity for support: {limit}"}
            for i, limit in enumerate((12, 20), 1)
        ],
    )
    row = Trial("single-memory", None).run(12, 25)
    assert row["answer"] is None and row["error"] == "missing_evidence"
    assert row["limit_status"] == {"support": "ambiguous", "servers": "missing"}


@pytest.mark.parametrize("arm", ["single-memory", "council-memory"])
def test_conflicting_limit_is_not_joint_evidence(monkeypatch, arm):
    recall = Agent.recall

    def contradictory(agent, query):
        hits = recall(agent, query)
        if agent.name != "servers":
            hits.append({"id": 5, "score": 1.0, "text": "Pilot capacity for support: 9"})
        return hits

    monkeypatch.setattr(Agent, "recall", contradictory)
    provider = Mock(mode="local")
    provider.count.return_value = 12
    row = Trial(arm, provider).run(12, 25)
    assert not row["both_limits_seen"]
    assert row["limit_status"] == {"support": "ambiguous", "servers": "present"}
    metrics = _summary([row])
    assert metrics["current_coverage"] == 0.5 and metrics["ambiguous_limits"] == 1
    assert metrics["accuracy"] == 1 and metrics["joint_accuracy"] == 0
    if arm == "council-memory":
        assert row["arbiter_measurements"] == {"servers": 25}


def test_public_counts_locate_first_proposal_mismatch():
    provider = Mock(mode="local")
    counts = [12, 20, 14, 16, 14, 17, 14]
    provider.count.side_effect = counts
    row = Trial("council-memory", provider).run(12, 25)
    trace = row["model_trace"]
    assert [e["count"] for e in trace] == counts
    assert [e["actor"] for e in trace] == ["support", "servers"] * 3 + ["arbiter"]
    assert [e["proposal_delta"] for e in trace[:2]] == [0, -5]
    assert all("proposal_delta" not in e for e in trace[2:])
    assert [e["own_limit_delta"] for e in trace[2:6]] == [2, -9, 2, -8]
    assert "own_limit_delta" not in trace[-1]
    assert row["capacity_delta"] == 2
    assert row["positions"]["revise"] == {"support": 14, "servers": 17}
    comparison = _summary([row])["council_comparison"]
    assert comparison["only_proposal_min_correct"] == comparison["disagree"] == 1
    assert comparison["decision_by_revision"]["disagree"]["wrong"] == 1
    assert row["arbiter_measurements"] == {"support": 12, "servers": 25}
    prompt = provider.count.call_args.args[1]
    assert prompt.endswith("support: 12\nservers: 25")
    assert "14 invitations" in prompt and "17 invitations" in prompt
    assert "Archived" not in prompt


def test_review_limits_change_only_the_four_review_requests_per_council():
    provider = Mock(mode="local")
    provider.count.return_value = 14
    anchored = evaluate(provider)
    requests = provider.count.call_args_list.copy()
    provider.reset_mock()
    baseline = evaluate(provider, review_limits=False)
    assert anchored["review_limits"] is True and baseline["review_limits"] is False
    assert len(requests) == provider.count.call_count == 128
    changed = 0
    for current, prior in zip(requests, provider.count.call_args_list, strict=True):
        if current.args[0] in ("critique", "revise"):
            changed += 1
            assert current.args[0] == prior.args[0]
            assert current.args[1].startswith(
                prior.args[1] + "\nYour team's measured capacity:"
            )
        else:
            assert current == prior
    assert changed == 4 * 2 * len(CASES)


def test_review_uses_own_measurement_even_when_proposal_differs():
    provider = Mock(mode="local")
    provider.count.side_effect = [12, 20, 14, 16, 14, 17, 14]
    row = Trial("council-memory", provider).run(12, 25)
    prompts = [call.args[1] for call in provider.count.call_args_list]
    assert "earlier proposal: 20" in prompts[3]
    for prompt, own, peer in zip(prompts[2:6], (12, 25, 12, 25), (25, 12, 25, 12), strict=True):
        assert f"measured capacity: {own}." in prompt
        assert f"measured capacity: {peer}." not in prompt
        assert "Archived" not in prompt
    assert row["answer"] == 14 and row["capacity_delta"] == 2


@pytest.mark.parametrize(
    "args", [[], ["--local", "--omit-limit"], ["--local", "--compare-arbiters", "sample"]]
)
def test_review_control_requires_paired_local_run(args):
    with pytest.raises(SystemExit) as failure:
        main(["--without-review-limits", *args])
    assert failure.value.code == 2


def test_revisions_only_changes_just_the_final_council_request():
    provider = Mock(mode="local")
    provider.count.return_value = 14
    anchored = evaluate(provider)
    requests = provider.count.call_args_list.copy()
    provider.reset_mock()
    baseline = evaluate(provider, revisions_only=True)
    assert anchored["model_arbitration"] == "with_measurements"
    assert baseline["model_arbitration"] == "revisions_only"
    assert len(requests) == provider.count.call_count == 128
    changed = 0
    for current, prior in zip(requests, provider.count.call_args_list, strict=True):
        if current != prior:
            changed += 1
            assert current.args[0] == prior.args[0] == "synthesize"
            assert current.args[1].startswith(prior.args[1] + "\nMeasured limits")
    assert changed == 2 * len(CASES)
    for arm in ARMS:
        for row in baseline["trials"][arm]:
            assert row["arbiter_measurements"] == ({} if arm.startswith("council") else None)
            assert row["answer"] == 14


@pytest.mark.parametrize("include", [False, True])
def test_untagged_reading_never_substitutes_for_a_team_record(monkeypatch, include):
    recall = Agent.recall

    def mixed(agent, query):
        hits = recall(agent, query)
        if agent.name == "servers":
            return hits
        return (hits if include else []) + [{"id": 8, "text": "Pilot capacity: 7", "score": 1}]

    monkeypatch.setattr(Agent, "recall", mixed)
    provider = Mock(mode="local")
    provider.count.return_value = 12
    row = Trial("council-memory", provider).run(12, 25)
    assert row["both_limits_seen"] is include
    assert row["arbiter_measurements"].get("support") == (12 if include else None)
    expected = "12" if include else "unavailable"
    for i in (2, 4):
        assert f"measured capacity: {expected}." in provider.count.call_args_list[i].args[1]


def test_ambiguous_or_missing_readings_are_not_guessed(monkeypatch):
    provider = Mock(mode="local")
    provider.count.return_value = 8
    trial = Trial("council-memory", provider)
    assert trial.run(0, 9)["arbiter_measurements"] == {"support": 0, "servers": 9}
    for i in (2, 4):
        assert "measured capacity: 0." in provider.count.call_args_list[i].args[1]
    provider.reset_mock()
    recall = Agent.recall

    def ambiguous(agent, query):
        if agent.name == "servers":
            return []
        return recall(agent, query) + [
            {"id": 3, "text": "Pilot capacity for support: 7", "score": 1}
        ]

    monkeypatch.setattr(Agent, "recall", ambiguous)
    row = trial.run(2, 3)
    assert row["arbiter_measurements"] == {}
    for call in provider.count.call_args_list[2:6]:
        assert "measured capacity: unavailable." in call.args[1]
    assert provider.count.call_args.args[1].endswith(
        "support: unavailable\nservers: unavailable"
    )
    assert row["answer"] == 8


def test_paths_separate_intermediate_regressions_from_unchanged_endpoints():
    provider = Mock(mode="local")
    trial = Trial("council-memory", provider)
    rows = []
    for replies in (
        [12, 25, 12, 25, 12, 25, 12],
        [12, 25, 14, 25, 14, 17, 12],
        [12, 25, 10, 25, 10, 17, 12],
        [12, 25, 12, 25, 12, ProviderError("fixture")],
        [12, 25, 12, 25, 12, 17, ProviderError("fixture")],
        [12, 25, 12, 25, 12, 12, 12],
    ):
        provider.count.side_effect = replies
        rows.append(trial.run(12, 25))
    summary = _summary(rows)
    assert provider.count.call_count == 41
    assert summary["council_comparison"]["both_correct"] == 4
    changes = summary["position_changes"]
    assert all(
        row["both_limits_seen"] and row["trials"] == len(row["trial_indices"])
        for row in changes
    )
    assert {(r["gap"], r["absolute_error"]): r["trial_indices"] for r in changes} == {
        ("unchanged", "unchanged"): [0],
        ("decreased", "increased"): [1, 2],
        ("missing", "missing"): [3],
        ("decreased", "unchanged"): [4, 5],
    }
    paths = summary["stage_paths"]
    assert all(p["proposal_min"] == "exact" and p["both_limits_seen"] for p in paths)
    assert {(p["revision_min"], p["decision"]): p["trials"] for p in paths} == {
        ("exact", "exact"): 2,
        ("over", "exact"): 1,
        ("under", "exact"): 1,
        ("missing", "missing"): 1,
        ("exact", "missing"): 1,
    }
    assert sum(p["trials"] for p in paths) == len(rows)


def test_widening_gap_can_improve_accuracy_and_keeps_evidence_groups_separate(monkeypatch):
    provider = Mock(mode="local")
    trial = Trial("council-memory", provider)
    rows = []
    for available in (True, False):
        if not available:
            monkeypatch.setattr(Agent, "recall", lambda self, query: [])
        provider.count.side_effect = [7, 7, 4, 10, 4, 10, 4]
        rows.append(trial.run(4, 10))
    assert provider.count.call_count == 14
    assert _summary(rows)["position_changes"] == [
        dict(
            gap="increased",
            absolute_error="decreased",
            both_limits_seen=seen,
            trials=1,
            trial_indices=[index],
        )
        for index, seen in enumerate((True, False))
    ]


def test_agreement_is_scored_separately_from_arbitration():
    provider = Mock(mode="local")
    trial = Trial("council-context", provider)
    rows = []
    for counts in (
        [0, 9, 0, 9, 3, 3, 3],
        [2, 9, 0, 9, 3, 3, 0],
        [2, 9, 0, 9, 0, 0, 1],
        [0, 9, 0, 9, 0, 9, 0],
        [0, 9, 0, 9, 0, 0, ProviderError("discard")],
        [0, 9, 0, 9, 0, ProviderError("discard")],
    ):
        provider.count.side_effect = counts
        rows.append(trial.run(0, 9))
    assert provider.count.call_count == 41
    metrics = _summary(rows)
    assert metrics["errors"] == {"provider": 2}
    assert metrics["accuracy"] == 2 / 6
    assert metrics["council_comparison"] == {
        "paired_decisions": 4,
        "both_correct": 1,
        "only_proposal_min_correct": 1,
        "only_decision_correct": 1,
        "neither_correct": 1,
        "revision_pairs": 5,
        "agree_correct": 2,
        "agree_wrong": 2,
        "disagree": 1,
        "decision_by_revision": {
            "agree_correct": {"correct": 0, "wrong": 1, "missing": 1},
            "agree_wrong": {"correct": 1, "wrong": 1, "missing": 0},
            "disagree": {"correct": 1, "wrong": 0, "missing": 0},
        },
    }


def test_same_accuracy_can_hide_opposite_arbitration_outcomes():
    provider = Mock(mode="local")
    trial = Trial("council-memory", provider)

    def compare(final):
        rows = []
        for revision, decision in zip((12, 14), final, strict=True):
            provider.count.side_effect = [12, 25, 12, 25, revision, revision, decision]
            rows.append(trial.run(12, 25))
        summary = _summary(rows)
        assert summary["accuracy"] == 0.5
        counts = summary["council_comparison"]
        return counts.pop("decision_by_revision"), counts

    kept, baseline = compare((12, 14))
    flipped, other = compare((14, 12))
    assert baseline == other
    assert kept["agree_wrong"]["correct"] == kept["agree_correct"]["wrong"] == 0
    assert flipped["agree_wrong"]["correct"] == flipped["agree_correct"]["wrong"] == 1


@pytest.mark.parametrize("failed_member,committed", [("support", []), ("servers", ["support"])])
@pytest.mark.parametrize("decision", [12, 14])
def test_episode_failure_keeps_decision_without_retry(
    monkeypatch, failed_member, committed, decision
):
    learn = Agent.learn
    writes = []

    def fail_write(agent, text, kind="fact", *, meta=None):
        if agent.name == failed_member and kind == "episode":
            agent.brain.db.execute("""CREATE TRIGGER fail BEFORE INSERT ON nodes
                BEGIN SELECT RAISE(ABORT,'fixture-only'); END""")
        result = learn(agent, text, kind, meta=meta)
        if kind == "episode":
            writes.append(agent.name)
        return result

    provider = Mock(mode="local")
    provider.count.side_effect = [12, 20, 14, 16, 14, 17, decision] * 2
    trial = Trial("council-memory", provider)
    with monkeypatch.context() as patch:
        patch.setattr(Agent, "learn", fail_write)
        row = trial.run(12, 25)
    assert writes == committed
    assert row["saved_agents"] == committed
    assert row["answer"] == decision and row["capacity_delta"] == decision - 12
    assert row["error"] == "storage" and row["episode_save"] == "unconfirmed"
    assert "fixture-only" not in str(row)
    assert provider.count.call_count == row["model_requests"] == 7
    assert all(call["error"] is None for call in row["model_trace"])
    assert row["time_to_answer_ms"] >= 0 and row["post_answer_ms"] >= 0
    second = trial.run(12, 25)
    assert second["episode_save"] == "confirmed" and second["error"] is None
    assert second["saved_agents"] == ["support", "servers"]
    assert provider.count.call_count == 14
    summary = _summary([row, second])
    assert summary["episode_saves"] == {"confirmed": 1, "unconfirmed": 1}
    assert summary["partial_episode_saves"] == len(committed)
    assert summary["errors"] == {"storage": 1}
    assert summary["accuracy"] == summary["joint_accuracy"] == (1 if decision == 12 else 0)
    assert summary["completed_accuracy"] == (0.5 if decision == 12 else 0)
    assert summary["wrong_answers"] == summary["over_capacity"] == (0 if decision == 12 else 2)
    assert summary["council_comparison"]["paired_decisions"] == 2


def test_storage_setup_can_fail_without_reporting_zero_latency(monkeypatch):
    provider = Mock(mode="local")
    monkeypatch.setattr(
        "brainhouse.experiment.TemporaryDirectory",
        Mock(side_effect=PermissionError("fixture-only")),
    )
    report = evaluate(provider)
    for arm in ARMS:
        stats = report["summary"][arm]
        assert stats["errors"] == {"storage_setup": len(CASES)}
        assert stats["timed_trials"] == 0 and stats["median_ms"] is None
        assert stats["accuracy"] == stats["wrong_answers"] == stats["calls"] == 0
        assert all(row["latency_ms"] is None for row in report["trials"][arm])
    assert all(p["matched"] == 0 for p in report["paired_latency"].values())
    omissions = omission_probe(provider)
    for pair in omissions["pairs"]:
        assert pair["full_inputs_differ"] is None and pair["omitted_inputs_match"] is None
    assert "fixture-only" not in str((report, omissions))
    provider.count.assert_not_called()


def test_failed_seeding_does_not_hide_the_other_trials(monkeypatch):
    learn = Agent.learn
    failed = False

    def fail_once(agent, text, kind="fact", **kwargs):
        nonlocal failed
        if not failed and agent.name == "servers" and kind == "fact":
            failed = True
            raise sqlite3.OperationalError("fixture-only")
        return learn(agent, text, kind, **kwargs)

    monkeypatch.setattr(Agent, "learn", fail_once)
    report = evaluate()
    rows = report["trials"]["council-memory"]
    assert rows[0]["error"] == "storage_setup" and rows[0]["episode_save"] == "not_reached"
    assert rows[0]["calls"] == {} and rows[0]["latency_ms"] is None
    assert all(r["correct"] and r["error"] is None for r in rows[1:])
    stats = report["summary"]["council-memory"]
    assert stats["timed_trials"] == 7 and stats["median_ms"] is not None
    assert stats["completed_accuracy"] == 7 / 8
    assert report["paired_latency"]["council-memory_minus_single-memory"]["excluded"] == 1


def test_cleanup_failure_preserves_decision_or_prior_error(monkeypatch):
    class Locked(TemporaryDirectory):
        def cleanup(self):
            super().cleanup()
            raise PermissionError("fixture-only")

    monkeypatch.setattr("brainhouse.experiment.TemporaryDirectory", Locked)
    provider = Mock(mode="local")
    provider.count.side_effect = [12] * 7 + [ProviderError("fixture-only")]
    trial = Trial("council-memory", provider)
    saved, failed = trial.run(12, 25), trial.run(12, 25)
    assert saved["answer"] == 12 and saved["episode_save"] == "confirmed"
    assert saved["error"] == "storage_cleanup" and saved["latency_ms"] >= 0
    assert failed["error"] == "provider" and failed["answer"] is None
    assert saved["cleanup_failed"] and failed["cleanup_failed"]
    assert "fixture-only" not in str((saved, failed))
    stats = _summary([saved, failed])
    assert stats["accuracy"] == 0.5 and stats["completed_accuracy"] == 0
    assert stats["cleanup_failures"] == 2 and stats["model_requests"] == 8


@pytest.mark.parametrize("flag", ["--repeat-council", "--planner-depth", "--changing-limits"])
def test_storage_error_in_offline_sweep_is_sanitized(monkeypatch, capsys, flag):
    monkeypatch.setattr(
        "brainhouse.experiment.TemporaryDirectory",
        Mock(side_effect=PermissionError("fixture-only")),
    )
    with pytest.raises(SystemExit) as failure:
        main([flag])
    output = capsys.readouterr()
    assert failure.value.code == 2 and not output.out
    assert "Temporary storage" in output.err and "fixture-only" not in output.err


def test_recall_failure_stops_before_inference_and_keeps_other_trials(monkeypatch):
    recall = Agent.recall
    fail = True

    def interrupted(agent, *args, **kwargs):
        nonlocal fail
        if fail and agent.name == "support":
            fail = False
            raise sqlite3.OperationalError("fixture-only")
        return recall(agent, *args, **kwargs)

    monkeypatch.setattr(Agent, "recall", interrupted)
    report = evaluate()
    row = report["trials"]["council-context"][0]
    assert row["error"] == "storage" and row["episode_save"] == "not_reached"
    assert row["answer"] is None and row["time_to_answer_ms"] is None
    assert row["calls"] == {} and row["model_requests"] == 0
    assert "fixture-only" not in str(report)
    summary = report["summary"]["council-context"]
    assert summary["episode_saves"] == {"confirmed": 7, "not_reached": 1}
    assert summary["accuracy"] == summary["completed_accuracy"] == 7 / 8
    assert summary["wrong_answers"] == 0
    assert report["paired_latency"]["council-context_minus_single-context"]["excluded"] == 1
    assert report["summary"]["single-context"]["episode_saves"] == {"not_applicable": 8}


def test_failed_review_preserves_attempts_only():
    provider = Mock(mode="local")
    provider.count.side_effect = [12, 25, ProviderError("discard", reason="invalid"), 4]
    trial = Trial("council-context", provider)
    row = trial.run(12, 25)
    assert row["model_requests"] == provider.count.call_count == 3
    assert row["time_to_answer_ms"] is None and row["post_answer_ms"] is None
    assert row["latency_ms"] >= 0
    assert row["arbiter_measurements"] is None
    assert row["limit_status"] == {"support": "present", "servers": "present"}
    assert "discard" not in str(row)
    failure = row["model_trace"][-1]
    assert failure["latency_ms"] >= 0
    assert failure["input_chars"] > 0
    assert failure == dict(
        actor="support",
        stage="critique",
        input_chars=failure["input_chars"],
        count=None,
        error="invalid",
        latency_ms=failure["latency_ms"],
    )
    provider.count.side_effect = [4] * 7
    assert trial.run(4, 4)["model_requests"] == 7
    assert len(row["model_trace"]) == 3


def test_provider_errors_remain_in_denominator():
    provider = Mock(mode="local")
    provider.count.side_effect = ProviderError("not reported")
    summary = evaluate(provider)["summary"]
    for arm, metrics in summary.items():
        stage = "synthesize" if arm.startswith("single") else "propose"
        assert metrics["missing_limits"] == 0
        assert metrics["skipped_limits"] == (0 if stage == "synthesize" else len(CASES))
        assert metrics["current_coverage"] == (1 if stage == "synthesize" else 0.5)
        assert list(metrics["model_stages"]) == [stage]
        stats = metrics["model_stages"][stage]
        assert metrics["input_chars"] == stats["input_chars"] > 0
        assert stats["requests"] == stats["failures"] == len(CASES)
        assert stats["transport"] == {"unknown": len(CASES)}
        assert stats["median_ms"] >= 0
        assert metrics["accuracy"] == metrics["wrong_answers"] == 0
        assert metrics["joint_accuracy"] == 0
        assert metrics["over_capacity"] == metrics["under_capacity"] == 0
        assert metrics["errors"] == {"provider": len(CASES)}
        assert metrics["model_requests"] == len(CASES)


def test_cloud_mode_disallowed():
    with pytest.raises(ValueError):
        evaluate(PilotModel("cloud", "https://example.invalid", "fixture"))


def test_old_decisions_cannot_stand_in_for_a_missing_model_measurement(monkeypatch):
    from brainhouse.model import ModelReviewer
    from brainhouse.pilot import MissingCapacity, Reviewer

    original = Reviewer.__call__
    proposals = []

    def capture(reviewer, stage, prompt):
        if stage == "propose":
            proposals.append(prompt)
        return original(reviewer, stage, prompt)

    monkeypatch.setattr(Reviewer, "__call__", capture)
    rows = _repeat_case([(5, 0), (5, 1), (5, 2)], "distinct", changing=True)
    assert rows[-1]["answer"] is None
    prompt = proposals[-1]
    assert [
        json.loads(line)["synthesis"] for line in prompt.splitlines() if line.startswith("{")
    ] == ["Invite 0 users.", "Invite 1 users."]
    provider = Mock()
    with pytest.raises(MissingCapacity):
        ModelReviewer(provider, "support")("propose", prompt)
    provider.count.assert_not_called()


def test_provider_refusal_is_not_a_successful_omission_abstention(endpoint):
    message = {"role": "assistant", "content": '{"count":null}', "refusal": "fixture-only"}
    endpoint.raw_reply = json.dumps({"choices": [{"message": message}]}).encode()
    model = PilotModel("local", endpoint.origin, "fixture")
    trial = Trial("single-memory", model, allow_abstention=True)
    row = trial.run(12, 25, omit="support")
    assert row["answer"] is None and not row["abstained"]
    assert row["error"] == "provider"
    assert row["model_trace"][0]["error"] == "invalid"
    assert "fixture-only" not in json.dumps(row)
    assert len(endpoint.calls) == 1


def test_transport_separates_attempts_delivery_and_valid_counts(endpoint, monkeypatch):
    from http.client import HTTPConnection

    trial = Trial("single-context", PilotModel("local", endpoint.origin, "fixture"))
    rows = []

    def offline(*args):
        raise ConnectionRefusedError("discard-me")

    with monkeypatch.context() as patch:
        patch.setattr(HTTPConnection, "connect", offline)
        rows.append(trial.run(0, 12))
    assert not endpoint.calls
    endpoint.disconnect = True
    rows.append(trial.run(0, 12))
    endpoint.disconnect = False
    endpoint.replies = ["discard-me", "invalid", '{"count":0}']
    endpoint.status = 503
    rows.append(trial.run(0, 12))
    endpoint.status = 200
    rows.append(trial.run(0, 12))
    rows.append(trial.run(0, 12))
    summary = _summary(rows)
    stage = summary["model_stages"]["synthesize"]
    assert stage["requests"] == summary["model_requests"] == 5
    assert len(endpoint.calls) == 4
    assert stage["transport"] == {"send_unconfirmed": 1, "sent": 1, "response": 3}
    assert stage["numeric_replies"] == summary["accuracy"] * 5 == 1
    assert stage["abstentions"] == 0 and stage["failures"] == 4
    assert [row["model_trace"][0]["error"] for row in rows] == ["unavailable"] * 3 + [
        "invalid",
        None,
    ]
    assert [row["model_trace"][0]["transport"] for row in rows] == [
        "send_unconfirmed",
        "sent",
    ] + ["response"] * 3
    assert all(
        value not in json.dumps([rows, summary])
        for value in ("discard-me", endpoint.origin, "fixture")
    )
