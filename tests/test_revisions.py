"""Corrections retain provenance without returning retired facts to the council."""

import json
import math
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from itertools import permutations

import pytest

from brainhouse import (
    Agent,
    EvidenceUnavailable,
    House,
    RecallPolicy,
    StaleProposal,
    inspect_round,
    read_decision_at,
    read_round_decision,
    run_council,
)
from brainhouse.retrieval_probe import FACTS


@pytest.mark.parametrize("damage", ["missing", "malformed", "duplicate"])
def test_broken_chain_excluded_after_restart_before_semantic_search(tmp_path, damage):
    from uuid import uuid4

    house = House(tmp_path)
    east, west = house.apartment("east"), house.apartment("west")
    first, second = uuid4(), uuid4()
    for home in (east, west):
        with Agent(home) as agent:
            fact = agent.learn("pilot fact")
            parent = fact
            for key, label in ((first, "first"), (second, "second")):
                parent = agent.learn(
                    json.dumps({"task": "pilot", "synthesis": label}),
                    "episode",
                    round_id=key,
                    meta={"proposal_sources": [{"id": parent, "score": 1}]},
                )
            legacy = agent.learn("pilot legacy", "episode")
            if home == east:
                with agent.brain.db as db:
                    if damage == "missing":
                        db.execute("DELETE FROM nodes WHERE id=?", (fact,))
                    else:
                        raw = (
                            '{"proposal_sources":[{}]}'
                            if damage == "malformed"
                            else ('{"proposal_sources":[{}],"proposal_sources":[]}')
                        )
                        db.execute("UPDATE nodes SET meta=? WHERE id=2", (raw,))

    batches = []

    def encode(texts):
        batches.append(texts)
        return [[1] for _ in texts]

    with Agent(east, encoder=encode) as a, Agent(west) as b:
        direct = inspect_round(first, [a, b])["participants"]
        assert direct["east"]["status"] == ("outdated" if damage == "missing" else "invalid")
        indirect = inspect_round(second, [a, b])["participants"]
        assert indirect["east"]["status"] == "outdated"
        assert indirect["west"]["status"] == "current"
        assert a.read_episode(parent)["has_replaced_source"] is True
        assert a.read_episode(legacy)["has_replaced_source"] is None
        hits = a.recall("pilot", kinds=("episode",))
        assert [hit["id"] for hit in hits] == [legacy]
        assert batches == [["pilot", "pilot legacy"]]
        assert a.brain.sources_current((legacy,))
        assert not a.brain.sources_current((parent,))
        independent = a.learn("pilot", "note")
        assert not a.brain.db.execute(
            "SELECT 1 FROM edges WHERE src=? AND dst IN (2,3)", (independent,)
        ).fetchall()


@pytest.mark.parametrize("reinforce", [False, True])
def test_source_disappears_during_encoding(tmp_path, reinforce):
    home = House(tmp_path).apartment("east")
    with Agent(home) as writer:
        fact = writer.learn("pilot")
        writer.learn(
            "pilot old", "episode", meta={"proposal_sources": [{"id": fact, "score": 1}]}
        )
        independent = writer.learn("pilot legacy", "episode")

        def encode(texts):
            with writer.brain.db as db:
                db.execute("DELETE FROM nodes WHERE id=?", (fact,))
            return [[1] for _ in texts]

        with Agent(home, encoder=encode) as reader:
            hits = reader.recall("pilot", k=1, reinforce=reinforce, min_facts=1)
            assert [hit["id"] for hit in hits] == [independent]


@pytest.mark.parametrize("separate_connection", [False, True])
def test_read_round_decision_declines_a_change_during_inspection(
    tmp_path, monkeypatch, separate_connection
):
    from uuid import uuid4

    house = House(tmp_path)
    key = uuid4()
    with (
        Agent(house.apartment("east")) as a,
        Agent(house.apartment("west")) as b,
        Agent(a.home) as other,
    ):
        for agent in (a, b):
            fact = agent.learn("pilot fact")
            agent.learn(
                '{"task":"pilot","synthesis":"0"}',
                "episode",
                round_id=key,
                meta={"proposal_sources": [{"id": fact, "score": 1}]},
            )
        assert read_round_decision(key, [a, b], expected_task="pilot") == "0"
        read = b.read_episode

        def change_after_first_copy(episode):
            writer = other if separate_connection else a
            writer.retire_episode(writer.episode_for_round(key))
            return read(episode)

        monkeypatch.setattr(b, "read_episode", change_after_first_copy)
        assert read_round_decision(key, [a, b], expected_task="pilot") is None


def test_round_lookup_cannot_infer_supersession_from_newer_votes(tmp_path):
    from uuid import uuid4

    house = House(tmp_path)
    first, second = uuid4(), uuid4()

    def reply(stage, prompt):
        return "Review pilot"

    with (
        Agent(house.apartment("east"), respond=reply) as a,
        Agent(house.apartment("west"), respond=reply) as b,
    ):
        members = [a, b]
        for agent in members:
            agent.learn("Pilot capacity: 12")
        for key, decision in ((first, "Invite 8 users."), (second, "Invite 10 users.")):
            run_council(
                "Pilot capacity",
                members,
                round_id=key,
                recall_policy=RecallPolicy(kinds=("fact",)),
                arbitrate=lambda stage, prompt, answer=decision: answer,
            )
        # Both rounds still have valid sources. Only the caller knows which vote to use.
        assert (
            read_round_decision(first, members, expected_task="Pilot capacity")
            == "Invite 8 users."
        )
        assert (
            read_round_decision(second, members, expected_task="Pilot capacity")
            == "Invite 10 users."
        )
        a.retire_episode(a.episode_for_round(first))
        assert read_round_decision(first, members, expected_task="Pilot capacity") is None
        assert (
            read_round_decision(second, members, expected_task="Pilot capacity")
            == "Invite 10 users."
        )


def test_read_round_decision_does_not_fall_back_after_partial_update(tmp_path):
    from uuid import uuid4

    from brainhouse.pilot import Reviewer, decide

    home = House(tmp_path)
    original, updated = uuid4(), uuid4()
    task = "Pilot capacity"

    def interrupt(name, key):
        raise RuntimeError("Interrupted after first receipt")

    with (
        Agent(home.apartment("support"), respond=Reviewer()) as a,
        Agent(home.apartment("servers"), respond=Reviewer()) as b,
    ):
        old = a.learn("Pilot capacity: 12")
        b.learn("Pilot capacity: 25")
        run_council(task, [a, b], arbitrate=decide, round_id=original)
        assert read_round_decision(original, [a, b], expected_task=task) == "Invite 12 users."
        assert read_round_decision(original, [a, b], expected_task="Other") is None
        a.correct_fact(old, "Pilot capacity: 3")
        with pytest.raises(RuntimeError, match="Interrupted"):
            run_council(task, [a, b], arbitrate=decide, round_id=updated, on_episode=interrupt)

    with Agent(a.home) as east, Agent(b.home) as west:
        for agent in (east, west):
            agent.brain.db.execute("PRAGMA query_only=ON")
        assert west.episode_for_round(updated) is None
        assert east.episode_for_round(updated) is not None
        assert west.recall(task, kinds=("episode",), reinforce=False)
        for key in (original, updated, uuid4()):
            assert read_round_decision(key, [east, west], expected_task=task) is None


@pytest.mark.parametrize(
    "defect", ["untracked", "empty", "conflict", "task", "blank", "invalid", "retired"]
)
def test_read_round_decision_requires_agreement_and_current_sources(tmp_path, defect):
    from uuid import uuid4

    key = uuid4()
    house = House(tmp_path)
    with Agent(house.apartment("east")) as a, Agent(house.apartment("west")) as b:
        for agent in (a, b):
            fact = agent.learn("pilot fact")
            meta = {"proposal_sources": [{"id": fact, "score": 1}]}
            text = {"task": "pilot", "synthesis": " " if defect == "blank" else "0"}
            if agent is b:
                if defect == "untracked":
                    meta = None
                elif defect == "empty":
                    meta = {"proposal_sources": []}
                elif defect == "conflict":
                    text["synthesis"] = "1"
                elif defect == "task":
                    text["task"] = "another pilot"
                elif defect == "invalid":
                    del text["synthesis"]
            episode = agent.learn(json.dumps(text), "episode", round_id=key, meta=meta)
        if defect == "retired":
            b.retire_episode(episode)
        assert read_round_decision(key, [a, b], expected_task="pilot") is None


@pytest.mark.parametrize("facts_only", [False, True])
def test_inspect_round_after_delayed_peer_retirement(tmp_path, facts_only):
    from uuid import uuid4

    from brainhouse.pilot import Reviewer, decide

    house = House(tmp_path)
    first, second = uuid4(), uuid4()
    with (
        Agent(house.apartment("support"), respond=Reviewer()) as owner,
        Agent(house.apartment("servers"), respond=Reviewer()) as peer,
    ):
        old = owner.learn("Pilot capacity: 12")
        peer.learn("Pilot capacity: 25")
        run_council("Pilot capacity", [owner, peer], arbitrate=decide, round_id=first)
        owner.correct_fact(old, "Pilot capacity: 3")
        previous = inspect_round(first, [owner, peer])
        assert previous["same_task"] and previous["same_synthesis"]
        assert previous["participants"]["support"]["status"] == "outdated"
        assert previous["participants"]["servers"]["status"] == "current"
        result = run_council(
            "Pilot capacity",
            [owner, peer],
            arbitrate=decide,
            round_id=second,
            recall_policy=RecallPolicy(kinds=("fact",)) if facts_only else None,
            require_current_sources=True,
        )
        assert result["synthesis"] == "Invite 3 users."
        assert (
            read_round_decision(second, [owner, peer], expected_task="Pilot capacity")
            == result["synthesis"]
        )
        strict = read_round_decision(
            second, [owner, peer], expected_task="Pilot capacity", verify_history=True
        )
        assert strict == (result["synthesis"] if facts_only else None)

    with Agent(owner.home) as east, Agent(peer.home) as west:
        west.retire_episode(west.episode_for_round(first))
        for agent in (east, west):
            agent.brain.db.execute("PRAGMA query_only=ON")
        assert (
            inspect_round(first, [east, west])["participants"]["servers"]["status"] == "retired"
        )
        report = inspect_round(second, [east, west])
        assert report["same_task"] and report["same_synthesis"]
        assert report["participants"]["support"]["status"] == "current"
        assert report["participants"]["servers"]["status"] == (
            "current" if facts_only else "outdated"
        )
        assert (
            bool(west.recall("Pilot capacity", kinds=("episode",), reinforce=False))
            == facts_only
        )
        assert read_round_decision(second, [east, west], expected_task="Pilot capacity") == (
            "Invite 3 users." if facts_only else None
        )
        for text in (str(second), second.hex, "Invite", "Pilot capacity"):
            assert text not in json.dumps(report)


def test_inspect_round_reports_historical_lookup_without_content_or_writes(tmp_path):
    from uuid import uuid4

    def reply(stage, prompt):
        return "fixture decision"

    key = uuid4()
    house = House(tmp_path)
    with (
        Agent(house.apartment("east"), respond=reply, encoder=lambda batch: []) as a,
        Agent(house.apartment("west"), respond=reply, lexical_mode="words") as b,
    ):
        a.learn("pilot east fixture")
        b.learn("pilot west fixture")
        run_council(
            "pilot",
            [a, b],
            arbitrate=reply,
            round_id=key,
            recall_policy=RecallPolicy(reinforce_fallback=False),
        )
        a.correct_fact(1, "revised pilot")
        b.retire_episode(2)

    with Agent(house.apartment("east")) as a, Agent(house.apartment("west")) as b:
        for member in (a, b):
            member.brain.db.execute("PRAGMA query_only=ON")
        default = inspect_round(key, [a, b])
        assert default["participants"] == {
            "east": {"episode": 2, "status": "outdated"},
            "west": {"episode": 2, "status": "retired"},
        }
        report = inspect_round(key, [a, b], include_retrieval=True)
        assert report == {
            **default,
            "participants": {
                "east": dict(
                    default["participants"]["east"],
                    source_count=1,
                    proposal_backend="lexical-fallback",
                    proposal_reinforced=False,
                ),
                "west": dict(
                    default["participants"]["west"],
                    source_count=1,
                    proposal_backend="words",
                    proposal_reinforced=True,
                ),
            },
        }
        for text in (str(key), key.hex, "pilot", "fixture", "decision", "score"):
            assert text not in json.dumps(report)
        with pytest.raises(TypeError, match="include_retrieval"):
            inspect_round(key, [a, b], include_retrieval=1)


def test_round_lookup_details_distinguish_unknown_empty_and_invalid(tmp_path):
    from uuid import uuid4

    house = House(tmp_path)
    key = uuid4()
    with Agent(house.apartment("east")) as a, Agent(house.apartment("west")) as b:
        a.learn(
            '{"task":"x","synthesis":"ok"}',
            "episode",
            round_id=key,
            meta={
                "proposal_sources": [],
                "proposal_backend": "unexpected fixture",
                "proposal_reinforced": True,
            },
        )
        partial = inspect_round(key, [a, b], include_retrieval=True)["participants"]
        unknown = dict(source_count=None, proposal_backend=None, proposal_reinforced=None)
        assert partial["west"] == dict(unknown, episode=None, status="missing")
        assert partial["east"] == dict(unknown, episode=1, status="no_sources", source_count=0)
        b.learn(
            "malformed",
            "episode",
            round_id=key,
            meta={
                "proposal_sources": [],
                "proposal_backend": "semantic",
                "proposal_reinforced": False,
            },
        )
        report = inspect_round(key, [a, b], include_retrieval=True)
        assert report["participants"]["west"] == dict(unknown, episode=1, status="invalid")
        assert "fixture" not in json.dumps(report)


def test_inspect_round_distinguishes_missing_conflicting_and_untracked_copies(tmp_path):
    from uuid import uuid4

    house = House(tmp_path)
    with Agent(house.apartment("east")) as a, Agent(house.apartment("west")) as b:
        key = uuid4()
        a.learn('{"task":"x","synthesis":"one"}', "episode", round_id=key)
        partial = inspect_round(key, [a, b])
        assert partial["same_synthesis"] is partial["same_task"] is None
        assert partial["participants"]["west"] == {"episode": None, "status": "missing"}
        b.learn("unrelated")
        b.learn(
            '{"task":"x","synthesis":"two"}',
            "episode",
            round_id=key,
            meta={"proposal_sources": []},
        )
        report = inspect_round(key, [a, b])
        assert report["same_task"] is True and report["same_synthesis"] is False
        assert report["participants"] == {
            "east": {"episode": 1, "status": "untracked"},
            "west": {"episode": 2, "status": "no_sources"},
        }
        invalid = uuid4()
        for agent in (a, b):
            agent.learn(
                '{"task":"x","task":"y","synthesis":"one"}', "episode", round_id=invalid
            )
        report = inspect_round(invalid, [a, b])
        assert report["same_task"] is report["same_synthesis"] is None
        assert all(row["status"] == "invalid" for row in report["participants"].values())
        with pytest.raises(ValueError):
            inspect_round(key, [a, a])
        a.brain.db.execute("BEGIN")
        with pytest.raises(RuntimeError, match="open transaction"):
            inspect_round(key, [a, b])


@pytest.mark.parametrize(
    "change,last_stage,saves",
    [
        ("propose", "propose", 0),
        ("critique", "critique", 0),
        ("revise", "revise", 0),
        ("arbiter", "revise", 0),
        ("synthesize", "synthesize", 0),
        ("first_save", "synthesize", 1),
        ("last_save", "synthesize", 2),
        ("saved", "saved", 2),
    ],
)
def test_current_sources_guard_at_stage_boundaries(tmp_path, change, last_stage, saves):
    from uuid import uuid4

    from brainhouse.pilot import Reviewer, decide

    house = House(tmp_path)
    events, receipts, decisions = [], {}, []
    key = uuid4()
    with (
        Agent(house.apartment("support"), respond=Reviewer()) as owner,
        Agent(house.apartment("servers"), respond=Reviewer()) as peer,
        Agent(owner.home) as writer,
    ):
        old = owner.learn("Pilot capacity: 12")
        peer.learn("Pilot capacity: 25")

        def update(stage):
            if stage == change:
                writer.correct_fact(old, "Pilot capacity: 3")

        def observe(event):
            events.append(event)
            if event.get("agent", "support") == "support":
                update(event["stage"])

        def vote(stage, prompt):
            decisions.append(decide(stage, prompt))
            update("arbiter")
            return decisions[-1]

        def receipt(name, nid):
            receipts[name] = nid
            update("first_save" if name == "support" else "last_save")

        with pytest.raises(StaleProposal):
            run_council(
                "Pilot capacity",
                [owner, peer],
                arbitrate=vote,
                observe=observe,
                on_episode=receipt,
                round_id=key,
                require_current_sources=True,
            )
        assert events[-1]["stage"] == last_stage
        assert decisions == (
            ["Invite 12 users."]
            if change == "arbiter" or last_stage in ("synthesize", "saved")
            else []
        )
        assert len(receipts) == saves
        for agent in (owner, peer):
            assert agent.episode_for_round(key) == receipts.get(agent.name)
            if agent.name in receipts:
                assert agent.retire_episode(receipts[agent.name])
        result = run_council(
            "Pilot capacity",
            [owner, peer],
            arbitrate=decide,
            require_current_sources=True,
        )
        assert result["synthesis"] == "Invite 3 users."


@pytest.mark.parametrize(
    "change,expected",
    [
        ("recall", []),
        ("skill", ["skill"]),
        ("propose", ["skill", "propose"]),
        ("critique", ["skill", "propose", "propose", "critique"]),
        ("revise", ["skill", "propose", "propose", "critique", "critique", "revise"]),
    ],
)
def test_guard_stops_before_next_callback_after_correction(tmp_path, change, expected):
    house = House(tmp_path)
    calls = []

    def respond(stage, prompt):
        calls.append(stage)
        return "pilot"

    with (
        Agent(house.apartment("east"), respond=respond) as east,
        Agent(house.apartment("west"), respond=respond) as west,
        Agent(east.home) as writer,
    ):
        old = east.learn("pilot capacity 12")

        def skill(task):
            calls.append("skill")
            if change == "skill":
                writer.correct_fact(old, "pilot capacity 3")
            return "ready"

        def observe(event):
            if event["stage"] == change and event["agent"] == "east":
                writer.correct_fact(old, "pilot capacity 3")

        east.add_skill("check", skill)
        with pytest.raises(StaleProposal):
            run_council(
                "pilot",
                [east, west],
                observe=observe,
                arbitrate=respond,
                require_current_sources=True,
            )
        assert calls == expected


@pytest.mark.parametrize("stage", ["propose", "critique", "revise", "synthesize"])
@pytest.mark.parametrize("source", ["direct", "earlier_peer"])
def test_guard_checks_in_flight_reply_before_publishing(tmp_path, stage, source):
    from uuid import uuid4

    house = House(tmp_path)
    first, last = uuid4(), uuid4()
    events = []
    calls = []

    def respond(operation, prompt):
        calls.append(operation)
        if operation == stage:
            with Agent(owner.home) as writer:
                writer.correct_fact(old, "pilot capacity 3")
            return "withdrawn answer"
        return "pilot"

    with (
        Agent(house.apartment("east"), respond=respond) as east,
        Agent(house.apartment("west"), respond=respond) as west,
        Agent(house.apartment("north")) as north,
    ):
        owner = north if source == "earlier_peer" else east
        old = owner.learn("pilot capacity 12")
        west.learn("pilot capacity 25")
        history = None
        if owner is north:
            _save_reference(north, first, "pilot", old)
            _save_reference(east, first, "pilot", east.learn("pilot"))
            history = {first: [north, east]}
        with pytest.raises(StaleProposal):
            run_council(
                "pilot",
                [east, west],
                arbitrate=respond,
                round_id=last,
                observe=events.append,
                require_current_sources=True,
                history_rosters=history,
            )
        assert calls[-1] == stage and calls.count(stage) == 1
        assert stage not in [event["stage"] for event in events]
        assert "withdrawn answer" not in json.dumps(events)
        assert east.episode_for_round(last) is west.episode_for_round(last) is None


def test_guard_checks_previous_participants_after_peer_skills(tmp_path):
    house = House(tmp_path)
    calls = []

    def reply(stage, prompt):
        calls.append(stage)
        return "pilot"

    with (
        Agent(house.apartment("east"), respond=reply) as east,
        Agent(house.apartment("west"), respond=reply) as west,
        Agent(east.home) as writer,
    ):
        old = east.learn("pilot capacity 12")

        def change(task):
            writer.correct_fact(old, "pilot capacity 3")
            return "ready"

        west.add_skill("check", change)
        west.add_skill("next", lambda _: calls.append("next") or "done")
        with pytest.raises(TypeError, match="before_skill"):
            west.propose("pilot", before_skill=True)
        with pytest.raises(TypeError, match="before_respond"):
            west.propose("pilot", before_respond=True)
        with pytest.raises(StaleProposal):
            run_council("pilot", [east, west], arbitrate=reply, require_current_sources=True)
        assert calls == ["propose"]


@pytest.mark.parametrize("withdraw", [True, False])
def test_old_roster_checked_between_skills(tmp_path, withdraw):
    from uuid import uuid4

    house = House(tmp_path)
    previous, current = uuid4(), uuid4()
    calls, events = [], []

    def respond(stage, prompt):
        calls.append(stage)
        return "pilot"

    with (
        Agent(house.apartment("east"), respond=respond) as east,
        Agent(house.apartment("west"), respond=respond) as west,
        Agent(house.apartment("north")) as north,
        Agent(north.home) as writer,
    ):
        _save_reference(east, previous, "pilot", east.learn("pilot"))
        old = _save_reference(north, previous, "pilot", north.learn("pilot"))
        west.learn("pilot")

        def refresh(task):
            calls.append("refresh")
            if withdraw:
                writer.retire_episode(old)
            else:
                writer.learn("unrelated note")
            return "ready"

        east.add_skill("refresh", refresh)
        east.add_skill("next", lambda _: calls.append("next") or "done")

        def run():
            return run_council(
                "pilot",
                [east, west],
                arbitrate=respond,
                observe=events.append,
                round_id=current,
                require_current_sources=True,
                history_rosters={previous: [east, north]},
                recall_policy=RecallPolicy(episode_round=previous),
            )

        if withdraw:
            with pytest.raises(StaleProposal):
                run()
            assert calls == ["refresh"]
            assert [e["stage"] for e in events] == ["task", "recall"]
            assert east.episode_for_round(current) is west.episode_for_round(current) is None
        else:
            assert run()["synthesis"] == "pilot"
            assert calls[:3] == ["refresh", "next", "propose"]
        assert east.brain.db.execute(
            "SELECT action, outcome FROM events WHERE etype='skill' ORDER BY id"
        ).fetchall() == (
            [("refresh", "ok")] if withdraw else [("refresh", "ok"), ("next", "ok")]
        )


def test_guard_follows_retired_ancestors_but_ignores_unrelated_writes(tmp_path):
    house = House(tmp_path)

    def reply(stage, prompt):
        return "pilot"

    with (
        Agent(house.apartment("east"), respond=reply, recall_k=1) as a,
        Agent(house.apartment("west"), respond=reply) as b,
        Agent(a.home) as writer,
    ):
        source = a.learn("unrelated", "episode")
        child = a.learn(
            "pilot", "episode", meta={"proposal_sources": [{"id": source, "score": 1}]}
        )
        other = a.learn("separate")
        refs = []

        def observe(event):
            if event["stage"] == "recall" and event["agent"] == "east":
                refs.extend(hit["id"] for hit in event["hits"])
                writer.correct_fact(other, "unrelated replacement")
            if event["stage"] == "revise" and event["agent"] == "west":
                writer.retire_episode(source)

        with pytest.raises(StaleProposal):
            run_council(
                "pilot", [a, b], observe=observe, arbitrate=reply, require_current_sources=True
            )
        assert refs == [child]
        assert a.read_episode(child)["has_replaced_source"]


def test_current_sources_require_explicit_reports_and_valid_local_ids(tmp_path):
    house = House(tmp_path)

    def reply(stage, prompt):
        return "pilot"

    with (
        Agent(house.apartment("east"), respond=reply) as a,
        Agent(house.apartment("west"), respond=reply) as b,
    ):

        def guarded():
            return run_council("pilot", [a, b], arbitrate=reply, require_current_sources=True)

        a.propose = lambda task: "pilot"
        with pytest.raises(TypeError, match="recall reports"):
            guarded()
        a.propose = lambda task, **options: "pilot"
        with pytest.raises(StaleProposal, match="Missing"):
            guarded()

        def report(task, *, on_recall):
            on_recall([{"id": 1, "score": 1}])
            return "pilot"

        a.propose = report
        b.learn("pilot")
        with pytest.raises(StaleProposal):
            guarded()
        a.learn("pilot")
        assert a.brain.sources_current((1, 1))
        with pytest.raises(ValueError):
            a.brain.sources_current((True,))
        a.brain.db.execute("BEGIN")
        with pytest.raises(RuntimeError, match="open transaction"):
            a.brain.sources_current((1,))
        a.brain.db.rollback()
        assert guarded()["synthesis"] == "pilot"


def test_retire_only_the_selected_peers_copy_after_a_limit_changes(tmp_path):
    from brainhouse.pilot import Reviewer, decide

    house = House(tmp_path)
    with (
        Agent(house.apartment("support"), respond=Reviewer()) as owner,
        Agent(house.apartment("servers"), respond=Reviewer()) as peer,
        Agent(house.apartment("staff"), respond=Reviewer()) as other,
    ):
        old = owner.learn("Pilot capacity: 12")
        peer.learn("Pilot capacity: 25")
        other.learn("Pilot capacity: 40")
        result = run_council("Pilot capacity", [owner, peer, other], arbitrate=decide)
        assert result["synthesis"] == "Invite 12 users."
        assert result["episodes"] == {"support": 2, "servers": 2, "staff": 2}
        independent = peer.learn("Pilot capacity reviewed separately", "episode")
        owner.correct_fact(old, "Pilot capacity: 30")
        assert not owner.recall("Pilot capacity", kinds=("episode",))
        before = peer.read_episode(2)
        assert not before["retired"] and not before["has_replaced_source"]
        assert any("Invite 12" in hit["text"] for hit in peer.recall("Pilot capacity"))
        assert peer.retire_episode(result["episodes"]["servers"])
        assert not peer.retire_episode(2)
        assert other.recall("Pilot capacity", kinds=("episode",))[0]["id"] == 2

    with Agent(house.apartment("servers"), respond=lambda stage, prompt: prompt) as reopened:
        assert reopened.read_episode(2) == {**before, "retired": True}
        assert not reopened.read_episode(independent)["retired"]
        proposal = reopened.propose("Pilot capacity")
        assert "Invite 12" not in proposal
        assert "reviewed separately" in proposal and "Pilot capacity: 25" in proposal


@pytest.mark.parametrize("reinforce", [True, False])
def test_external_retirement_during_encoding_skips_dependents(tmp_path, reinforce):
    home = House(tmp_path).apartment("team")
    batches = []
    with Agent(home) as writer:

        def encode(batch):
            batches.append(batch)
            if len(batches) == 2:
                assert writer.retire_episode(old)
            return [[1]] * len(batch)

        old = writer.learn("original", "episode")

        def cite(text, source):
            return writer.learn(
                text, "episode", meta={"proposal_sources": [{"id": source, "score": 1}]}
            )

        child = cite("child", old)
        grandchild = cite("grandchild", child)
        valid = writer.learn("remaining", "episode")
        with Agent(home, encoder=encode) as reader:
            reader.recall("test", reinforce=False)
            assert reader.recall("test", k=1, reinforce=reinforce)[0]["id"] == valid
            assert set(reader.brain._index._vectors) == {valid}
            assert reader.read_episode(old)["has_replaced_source"] is None
            for key in (child, grandchild, cite("late", grandchild)):
                history = reader.read_episode(key)
                assert history["has_replaced_source"] and not history["retired"]
            assert [h["id"] for h in reader.recall("test")] == [valid]
            assert batches[-1] == ["test"]
            assert (
                reader.brain.db.execute(
                    "SELECT SUM(energy) FROM nodes WHERE id<=?", (grandchild,)
                ).fetchone()[0]
                == 3
            )


def test_retire_newer_then_older_episode_evicts_both_vectors(tmp_path):
    home = House(tmp_path).apartment("team")
    with Agent(home, encoder=lambda batch: [[1]] * len(batch)) as agent:
        first, second, current = [agent.learn("shared decision", "episode") for _ in range(3)]
        agent.recall("shared decision")
        assert set(agent.brain._index._vectors) == {first, second, current}
        assert agent.retire_episode(second)
        assert agent.retire_episode(first)
        assert set(agent.brain._index._vectors) == {current}
        latest = agent.learn("shared decision", "episode")
        links = agent.brain.db.execute(
            "SELECT src, dst FROM edges WHERE src=? OR dst=?", (latest, latest)
        ).fetchall()
        assert links and all(set(link) == {latest, current} for link in links)


def test_retirement_validates_scope_and_preserves_transactions(tmp_path):
    home = House(tmp_path).apartment("team")
    with Agent(home) as agent:
        fact = agent.learn("limit")
        episode = agent.learn("decision", "episode")
        for bad in (fact, True, 0, 999, 2**63, "2"):
            with pytest.raises(ValueError):
                agent.retire_episode(bad)
        db = agent.brain.db
        db.execute("BEGIN")
        with pytest.raises(sqlite3.OperationalError):
            agent.retire_episode(episode)
        with pytest.raises(sqlite3.OperationalError):
            agent.correct_fact(fact, "new limit")
        assert db.in_transaction
        db.rollback()
        db.execute("""CREATE TRIGGER refuse BEFORE INSERT ON episode_retirements
                    BEGIN SELECT RAISE(ABORT,'fixture'); END""")
        with pytest.raises(sqlite3.IntegrityError):
            agent.retire_episode(episode)
        assert not db.in_transaction and not agent.read_episode(episode)["retired"]


def test_open_version_010_store_without_rewriting_history(tmp_path):
    home = House(tmp_path).apartment("planner")

    def vector(buckets):
        # Signed buckets from 0.1.0, independent of the current encoder.
        values = [0.0] * 256
        for bucket in buckets:
            values[abs(bucket)] = math.copysign(1 / math.sqrt(len(buckets)), bucket)
        return json.dumps(values)

    def snapshot(db):
        return [
            db.execute("SELECT * FROM nodes ORDER BY id").fetchall(),
            db.execute("SELECT * FROM edges ORDER BY src, dst").fetchall(),
            db.execute("SELECT * FROM events ORDER BY id").fetchall(),
        ]

    with closing(sqlite3.connect(home.brain_db)) as legacy, legacy:
        legacy.executescript("""
            CREATE TABLE nodes(
                id INTEGER PRIMARY KEY, kind TEXT, text TEXT, vec TEXT,
                energy REAL DEFAULT 1.0, created REAL, meta TEXT DEFAULT '{}');
            CREATE TABLE edges(
                src INTEGER, dst INTEGER, type TEXT DEFAULT 'similar',
                confidence REAL, relevance REAL DEFAULT 1.0, shadow INTEGER DEFAULT 0,
                UNIQUE(src, dst, type));
            CREATE TABLE events(
                id INTEGER PRIMARY KEY, ts REAL, etype TEXT, situation TEXT,
                action TEXT, outcome TEXT, consolidated INTEGER DEFAULT 0);
            INSERT INTO edges VALUES(2,1,'similar',0.6,1,0);
            INSERT INTO edges VALUES(3,1,'similar',0.447,1,1);
            INSERT INTO edges VALUES(3,2,'similar',0.447,1,1);
            INSERT INTO events VALUES(1,100,'skill','pilot','check','ok',0);
        """)
        legacy.executemany(
            "INSERT INTO nodes(kind,text,vec,energy,created) VALUES(?,?,?,?,?)",
            [
                ("fact", "Pilot opens Monday", vector([-25, 76, -156, 161, 251]), 1.2, 100),
                ("note", "Pilot opens soon", vector([-156, 161, -228, 237, 251]), 0.8, 101),
                ("episode", "Pilot", vector([161]), 1.0, 102),
            ],
        )
        original = snapshot(legacy)

    with Agent(home) as agent:
        assert snapshot(agent.brain.db) == original
        assert agent.episode_sources(3) is None
        hits = agent.recall("Pilot opens Monday")
        assert [(h["id"], h["score"]) for h in hits] == [(1, 1.1), (2, 0.54), (3, 0.447)]
        assert agent.brain.consolidate() == 1
        replacement = agent.correct_fact(1, "Pilot opens Thursday")

    with Agent(home) as agent:
        assert agent.brain.consolidate() == 0
        assert [item["id"] for item in agent.fact_history(1)] == [1, replacement]
        assert agent.episode_sources(3) is None
        facts = agent.brain.recall("Pilot opens Monday", kinds=("fact",))
        assert [hit["id"] for hit in facts] == [replacement]
        assert agent.brain.db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        assert not agent.brain.db.execute("PRAGMA foreign_key_check").fetchall()


def test_invalid_limit_cannot_reinforce_every_match(tmp_path):
    with Agent(House(tmp_path).apartment("planner")) as agent:
        agent.learn("Pilot opens Monday.")
        agent.learn("Pilot opens Friday.")
        with pytest.raises(TypeError):
            agent.recall("Pilot opens", 1.5)
        assert agent.brain.db.execute("SELECT SUM(energy) FROM nodes").fetchone() == (2.0,)


def test_history_survives_reopen_and_does_not_reinforce(tmp_path):
    home = House(tmp_path).apartment("planner")
    with Agent(home) as agent:
        first = agent.learn("Pilot opens Monday.")
        for _ in range(8):
            agent.recall("Pilot opens Monday.")
        second = agent.correct_fact(first, "Pilot opens Tuesday.")
        agent.learn("Unrelated entry.")
        third = agent.correct_fact(second, "Pilot opens Friday.")
    with Agent(home) as agent:
        before = agent.brain.db.execute("SELECT id,energy FROM nodes ORDER BY id").fetchall()
        history = agent.fact_history(second)
        assert history == agent.fact_history(third) == agent.fact_history(first)
        assert [r["id"] for r in history] == [first, second, third]
        assert [r["replaced_by"] for r in history] == [second, third, None]
        assert (
            before
            == agent.brain.db.execute("SELECT id,energy FROM nodes ORDER BY id").fetchall()
        )
        assert agent.recall("Pilot opens Monday.", 1)[0]["id"] == third
        assert agent.brain.stats()["nodes"] == 4


def test_corrections_do_not_cross_apartments_or_reach_prompts(tmp_path):
    house = House(tmp_path)
    prompts = []
    with (
        Agent(
            house.apartment("east"), respond=lambda stage, text: prompts.append(text) or "ok"
        ) as east,
        Agent(house.apartment("west")) as west,
    ):
        old = east.learn(FACTS["launch"])
        assert old == west.learn(FACTS["launch"])
        east.correct_fact(old, "The release date is Thursday.")
        east.propose("What is the latest release date?")
        assert "Thursday" in prompts[0] and "Monday" not in prompts[0]
        assert len(west.fact_history(old)) == 1
        assert west.recall("release date")[0]["text"] == FACTS["launch"]


def test_replaced_evidence_does_not_return_via_an_old_council(tmp_path):
    house = House(tmp_path)
    prompts = []

    def respond(stage, text):
        if stage == "propose":
            prompts.append(text)
        return "Pilot opens Monday."

    with (
        Agent(house.apartment("east"), respond=respond) as east,
        Agent(house.apartment("west"), respond=respond) as west,
    ):
        for agent in (east, west):
            agent.learn("Pilot opens Monday.")
        result = run_council("Pilot opens", [east, west], arbitrate=respond)
        episode = result["episodes"]["east"]
        assert east.read_episode(episode)["has_replaced_source"] is False
        east.correct_fact(1, "Pilot opens Thursday.")

    with (
        Agent(house.apartment("east"), respond=respond) as east,
        Agent(house.apartment("west"), respond=respond) as west,
    ):
        prompts.clear()
        run_council("Pilot opens", [east, west], arbitrate=respond)
        assert "Thursday" in prompts[0] and "Monday" not in prompts[0]
        assert "Monday" in prompts[1] and "Thursday" not in prompts[1]
        assert west.read_episode(episode)["has_replaced_source"] is False
        db = east.brain.db
        db.execute("PRAGMA query_only=ON")
        old = east.read_episode(episode)
        assert old["has_replaced_source"] is True
        assert old["proposal_sources"][0]["id"] == 1
        assert json.loads(old["text"])["synthesis"] == "Pilot opens Monday."
        assert db.execute("SELECT energy FROM nodes WHERE id=?", (episode,)).fetchone() == (1,)


def test_fact_only_proposals_keep_a_peers_old_decision_out_of_the_next_round(tmp_path):
    house = House(tmp_path)
    with (
        Agent(house.apartment("east"), respond=lambda *_: "Monday") as east,
        Agent(house.apartment("west"), respond=lambda *_: "After testing") as west,
    ):
        first = east.learn("Pilot opens Monday.")
        condition = west.learn("Pilot opens after testing.")
        prior = run_council(
            "Pilot opens", [east, west], arbitrate=lambda *_: "Pilot opens Monday."
        )
        episode = prior["episodes"]["west"]
        east.correct_fact(first, "Pilot opens Thursday.")
        assert west.read_episode(episode)["has_replaced_source"] is False
        assert "Monday" in west.read_episode(episode)["text"]

    prompts = []

    def respond(stage, text):
        if stage == "propose":
            prompts.append(text)
        return "review"

    with (
        Agent(house.apartment("east"), respond=respond) as east,
        Agent(
            house.apartment("west"), respond=respond, recall_kinds=("fact",), recall_k=1
        ) as west,
    ):
        result = run_council("Pilot opens", [east, west], arbitrate=respond)
        assert "Thursday" in prompts[0] and "after testing" in prompts[1]
        assert all("Monday" not in text for text in prompts)
        sources = west.episode_sources(result["episodes"]["west"])
        assert [hit["id"] for hit in sources] == [condition]
        assert any(
            "Monday" in hit["text"] for hit in west.recall("Pilot opens", reinforce=False)
        )
        assert west.brain.db.execute(
            "SELECT energy FROM nodes WHERE id=?", (episode,)
        ).fetchone() == (1,)


def test_revision_excludes_dependent_chains_but_keeps_independent_episodes(tmp_path):
    with Agent(House(tmp_path).apartment("planner")) as agent:

        def episode(source):
            meta = {"proposal_sources": [{"id": source, "score": 0.8}]}
            return agent.learn("pilot schedule", "episode", meta=meta)

        fact = agent.learn("pilot schedule")
        note = agent.learn("pilot schedule", "note")
        direct = episode(fact)
        indirect = episode(direct)
        independent = episode(note)
        legacy = agent.learn("pilot schedule", "episode")
        new = agent.correct_fact(fact, "pilot schedule")
        late = episode(indirect)
        assert agent.read_episode(late)["has_replaced_source"] is True
        assert agent.read_episode(legacy)["has_replaced_source"] is None
        assert agent.read_episode(independent)["has_replaced_source"] is False
        hits = agent.brain.recall("pilot schedule", kinds=("episode",))
        assert {h["id"] for h in hits} == {independent, legacy}
        assert not agent.brain.db.execute(
            "SELECT 1 FROM edges WHERE (src=? AND dst IN (?,?)) OR src=?",
            (new, direct, indirect, late),
        ).fetchall()


def test_reopen_filters_episodes_before_embedding_and_lexical_fallback(tmp_path):
    home = House(tmp_path).apartment("planner")
    with Agent(home) as writer:
        old = writer.learn("pilot schedule Monday")
        writer.learn(
            "pilot schedule Monday",
            "episode",
            meta={"proposal_sources": [{"id": old, "score": 1}]},
        )
        current = writer.correct_fact(old, "pilot schedule Thursday")
    batches = []

    def unavailable(batch):
        batches.append(batch)
        raise ValueError

    with Agent(home, encoder=unavailable) as reader:
        hits = reader.recall("pilot schedule", reinforce=False)
        assert [hit["id"] for hit in hits] == [current]
        assert reader.brain.last_retrieval == "lexical-fallback"
        assert batches == [["pilot schedule", "pilot schedule Thursday"]]


@pytest.mark.parametrize("reinforce", [True, False])
def test_episode_correction_during_encoding_refills_the_result(tmp_path, reinforce):
    home = House(tmp_path).apartment("team")
    with Agent(home) as writer:
        old = writer.learn("retired measurement")
        episode = writer.learn(
            "early decision", "episode", meta={"proposal_sources": [{"id": old, "score": 1}]}
        )
        other = writer.learn("independent measurement")
        batches = []

        def encode(batch):
            if not batches:
                writer.correct_fact(old, "updated measurement")
            batches.append(batch)
            return [[1.0]] * len(batch)

        with Agent(home, encoder=encode) as reader:
            assert reader.recall("measurement", 1, reinforce=reinforce)[0]["id"] == other
            assert set(reader.brain._index._vectors) == {other}
            assert reader.brain.recall("measurement", kinds=("episode",)) == []
            reader.recall("measurement")
            assert batches[-1] == ["measurement", "updated measurement"]
            assert reader.brain.db.execute(
                "SELECT energy FROM nodes WHERE id=?", (episode,)
            ).fetchone() == (1,)


def test_only_live_facts_accept_a_correction(tmp_path):
    with Agent(House(tmp_path).apartment("planner")) as agent:
        old = agent.learn("fact")
        current = agent.correct_fact(old, "corrected")
        episode = agent.learn("decision", "episode")
        for bad in (old, episode, 100, True, 0):
            with pytest.raises(ValueError):
                agent.correct_fact(bad, "fork")
        with pytest.raises(ValueError):
            agent.correct_fact(current, "  ")
        assert not agent.fact_history(episode)
        assert not agent.fact_history(100)
        assert agent.brain.stats()["nodes"] == 3


def test_new_links_skip_earlier_versions_but_keep_historical_edges(tmp_path):
    home = House(tmp_path).apartment("planner")
    with Agent(home) as agent:
        note = agent.learn("pilot launch capacity verified", kind="note")
        first = current = agent.learn("pilot launch capacity 0")
        historical = agent.brain.db.execute("SELECT * FROM edges").fetchall()
        assert len(historical) == 1
        for n in range(1, 9):
            current = agent.correct_fact(current, f"pilot launch capacity {n}")
    with Agent(home) as agent:
        db = agent.brain.db
        assert db.execute("SELECT * FROM edges WHERE src=?", (first,)).fetchall() == historical
        versions = [v["id"] for v in agent.fact_history(first)]
        assert len(versions) == 9
        assert db.execute("SELECT src, dst FROM edges ORDER BY src").fetchall() == [
            (version, note) for version in versions
        ]
        added = agent.learn("pilot launch capacity verified")
        assert set(db.execute("SELECT dst FROM edges WHERE src=?", (added,))) == {
            (note,),
            (current,),
        }


def test_failed_link_rolls_back_replacement_and_revision(tmp_path):
    with Agent(House(tmp_path).apartment("team")) as agent:
        old = agent.learn("pilot launch capacity 12")
        agent.learn("pilot launch capacity verified", kind="note")
        before = agent.brain.stats()
        agent.brain.db.execute("""CREATE TRIGGER fail BEFORE INSERT ON edges
                                  BEGIN SELECT RAISE(ABORT, 'interrupted'); END""")
        with pytest.raises(sqlite3.IntegrityError):
            agent.correct_fact(old, "pilot launch capacity 13")
        assert agent.brain.stats() == before
        assert agent.fact_history(old)[0]["replaced_by"] is None
        assert agent.recall("pilot launch capacity 12", 1)[0]["id"] == old


def test_failed_revision_is_atomic(tmp_path):
    with Agent(House(tmp_path).apartment("team"), encoder=lambda b: [[1]] * len(b)) as agent:
        old = agent.learn("pilot capacity 12")
        agent.recall("pilot capacity")
        agent.brain.db.execute("""CREATE TRIGGER fail BEFORE INSERT ON fact_revisions
                                  BEGIN SELECT RAISE(ABORT, 'interrupted'); END""")
        with pytest.raises(sqlite3.IntegrityError):
            agent.correct_fact(old, "pilot capacity 13")
        assert old in agent.brain._index._vectors
        assert agent.brain.stats() == {"nodes": 1, "edges": 0, "shadow_edges": 0}
        assert agent.recall("pilot capacity")[0]["id"] == old


@pytest.mark.parametrize("reinforce", [True, False])
def test_revision_during_semantic_encoding(tmp_path, reinforce):
    home = House(tmp_path).apartment("team")
    with Agent(home) as writer:
        old = writer.learn("old schedule")
        other = writer.learn("independent schedule")
        batches = []

        def encode(batch):
            if not batches:
                writer.correct_fact(old, "new schedule")
            batches.append(batch)
            return [[1.0] for text in batch]

        with Agent(home, encoder=encode) as reader:
            writes = reader.brain.db.total_changes
            assert reader.recall("schedule", 1, reinforce=reinforce)[0]["id"] == other
            assert reader.brain.db.total_changes - writes == int(reinforce)
            assert set(reader.brain._index._vectors) == {other}
            hits = reader.recall("schedule")
            assert {hit["text"] for hit in hits} == {"independent schedule", "new schedule"}
            assert batches[-1] == ["schedule", "new schedule"]
            assert reader.brain.db.execute(
                "SELECT energy FROM nodes WHERE id=?", (old,)
            ).fetchone() == (1.0,)


@pytest.mark.parametrize("separate", [False, True])
@pytest.mark.parametrize("unique", [False, True])
@pytest.mark.parametrize("reinforce", [False, True])
def test_correction_during_encoding_cannot_restore_obsolete_vectors(
    tmp_path, separate, unique, reinforce
):
    home = House(tmp_path).apartment("member")
    replacements = []

    def encode(batch):
        if not replacements:
            writer = peer if separate else reader
            replacements.append(writer.correct_fact(old, "current schedule"))
        return [[1]] * len(batch)

    with Agent(home, encoder=encode) as reader, Agent(home) as peer:
        old = reader.learn("previous schedule")
        if unique:
            with pytest.raises(EvidenceUnavailable, match="changed"):
                reader.recall("schedule", require_unique=True, reinforce=reinforce)
        else:
            assert reader.recall("schedule", reinforce=reinforce) == []
        assert not reader.brain.db.in_transaction
        assert old not in reader.brain._index._vectors
        assert [h["id"] for h in reader.recall("schedule")] == replacements
        assert set(reader.brain._index._vectors) == set(replacements)


@pytest.mark.parametrize("when", ["filter", "encoder"])
def test_retiring_during_search_evicts_only_invalid_episode_vectors(tmp_path, when):
    def encode(batch):
        if when == "encoder":
            reader.retire_episode(old)
        return [[1]] * len(batch)

    def accept(kind, text):
        if when == "filter" and text == "prior":
            reader.retire_episode(old)
        return True

    with Agent(House(tmp_path).apartment("member"), encoder=encode) as reader:
        old = reader.learn("prior", "episode")
        reader.learn(
            "dependent", "episode", meta={"proposal_sources": [{"id": old, "score": 1}]}
        )
        valid = reader.learn("independent", "episode")
        assert [h["id"] for h in reader.recall("decision", accept=accept)] == [valid]
        assert set(reader.brain._index._vectors) == {valid}


def test_cache_tracks_current_facts_without_losing_history(tmp_path):
    with Agent(House(tmp_path).apartment("team"), encoder=lambda b: [[1]] * len(b)) as agent:
        current = agent.learn("version 0")
        agent.recall("query")
        for n in range(1, 33):
            current = agent.correct_fact(current, f"version {n}")
            assert not agent.brain._index._vectors
            assert agent.recall("query")[0]["id"] == current
            assert set(agent.brain._index._vectors) == {current}
        assert len(agent.fact_history(current)) == 33


@pytest.mark.parametrize("callback", ["filter", "encoder", "fallback"])
@pytest.mark.parametrize("savepoint", [False, True])
@pytest.mark.parametrize("unique", [False, True])
def test_inspection_drops_rolled_back_draft_before_id_reuse(
    tmp_path, callback, savepoint, unique
):
    home = House(tmp_path).apartment("reader")
    batches = []
    pending = True

    def cancel():
        nonlocal pending
        pending = False
        if savepoint:
            db.execute("ROLLBACK TO draft")
        else:
            db.rollback()

    def accept(kind, text):
        if callback == "filter" and pending:
            cancel()
        return True

    def encode(batch):
        batches.append(batch)
        if pending:
            cancel()
            if callback == "fallback":
                raise ValueError("encoding failed")
        return [[1]] * len(batch)

    with Agent(home, encoder=encode) as reader, Agent(home) as peer:
        fact = reader.learn("pilot initial")
        db = reader.brain.db
        db.execute("BEGIN")
        if savepoint:
            db.execute("SAVEPOINT draft")
        draft = reader.brain._insert("pilot draft", "fact", None, replaces=fact)

        def inspect():
            return reader.recall("pilot", reinforce=False, accept=accept, require_unique=unique)

        if unique:
            with pytest.raises(EvidenceUnavailable, match="changed"):
                inspect()
        else:
            assert inspect() == []
        assert db.in_transaction == savepoint
        assert not reader.brain._index._vectors
        if callback == "filter":
            assert not batches
        db.rollback()
        current = peer.correct_fact(fact, "pilot final")
        assert current == draft
        assert [h["text"] for h in inspect()] == ["pilot final"]
        assert batches[-1] == ["pilot", "pilot final"]
        assert set(reader.brain._index._vectors) == {current}


def test_rollback_restoring_second_candidate_invalidates_uniqueness(tmp_path):
    def encode(batch):
        db.execute("ROLLBACK TO hide")
        return [[1]] * len(batch)

    with Agent(House(tmp_path).apartment("member"), encoder=encode) as reader:
        reader.learn("pilot first")
        second = reader.learn("pilot second")
        db = reader.brain.db
        db.execute("SAVEPOINT hide")
        db.execute("DELETE FROM nodes WHERE id=?", (second,))
        with pytest.raises(EvidenceUnavailable, match="changed"):
            reader.recall("pilot", reinforce=False, require_unique=True)
        assert db.in_transaction
        assert db.execute("SELECT COUNT(*) FROM nodes").fetchone() == (2,)
        db.rollback()


def test_rolled_back_replacement_cannot_hide_a_committed_revision(tmp_path):
    home = House(tmp_path).apartment("planner")
    with Agent(home, encoder=lambda batch: [[1]] * len(batch)) as reader, Agent(home) as writer:
        first = reader.learn("first")
        second = reader.learn("second")
        episode = reader.learn(
            "earlier decision",
            "episode",
            meta={"proposal_sources": [{"id": second, "score": 1}]},
        )
        brain = reader.brain
        reader.recall("query", reinforce=False)
        before = brain._index._vectors.copy()
        brain.db.execute("BEGIN")
        tentative = brain._insert("draft", "fact", None, replaces=first)
        assert {h["id"] for h in reader.recall("query", reinforce=False)} == {
            second,
            episode,
            tentative,
        }
        assert brain.db.in_transaction
        assert brain._index._vectors == before
        brain.db.rollback()

        # The other connection reuses the same ID but replaces another fact.
        committed = writer.correct_fact(second, "final")
        assert committed == tentative
        assert {h["id"] for h in reader.recall("query", reinforce=False)} == {first, committed}
        assert set(brain._index._vectors) == {first, committed}
        assert reader.read_episode(episode)["has_replaced_source"] is True


def test_reinforcement_reuses_history_but_still_reranks_and_rechecks_writes(tmp_path):
    home = House(tmp_path).apartment("planner")
    with Agent(home) as reader, Agent(home) as writer:
        fact = reader.learn("pilot")
        first = reader.learn(
            "pilot", "episode", meta={"proposal_sources": [{"id": fact, "score": 1}]}
        )
        later = reader.learn(
            "pilot", "episode", meta={"proposal_sources": [{"id": first, "score": 1}]}
        )
        db = reader.brain.db
        queries = []
        db.set_trace_callback(queries.append)
        try:
            for i in range(4):
                hit = reader.recall("pilot", k=1, kinds=("episode",))[0]
                assert hit["id"] == first
                assert hit["score"] == pytest.approx(1 + i * 0.05)
                reader.recall("pilot", kinds=("fact",))
                assert reader.brain.sources_current((later,))
            assert sum("SELECT id, meta FROM nodes" in q for q in queries) == 1
            writer.correct_fact(fact, "pilot replacement")
            assert reader.recall("pilot", kinds=("episode",)) == []
            assert not reader.brain.sources_current((later,))
            assert sum("SELECT id, meta FROM nodes" in q for q in queries) == 2
        finally:
            db.set_trace_callback(None)


def test_reinforcement_trigger_cannot_preserve_withdrawn_sources(tmp_path):
    with Agent(House(tmp_path).apartment("planner")) as agent:
        episode = agent.learn("pilot", "episode")
        agent.brain.db.execute(
            """CREATE TEMP TRIGGER withdraw AFTER UPDATE OF energy ON nodes
               BEGIN INSERT INTO episode_retirements(episode_id) VALUES (NEW.id); END"""
        )
        assert agent.recall("pilot")[0]["id"] == episode
        assert not agent.brain.sources_current((episode,))
        assert agent.recall("pilot") == []


def test_episode_cache_tracks_local_and_external_changes_and_rollback(tmp_path, monkeypatch):
    home = House(tmp_path).apartment("planner")
    with Agent(home) as reader, Agent(home) as writer:
        fact = reader.learn("pilot Monday")
        meta = {"proposal_sources": [{"id": fact, "score": 1}]}
        episode = reader.learn("pilot Monday", "episode", meta=meta)
        brain = reader.brain
        scans = []
        scan = brain._scan_outdated_episodes

        def count_scans():
            scans.append(1)
            return scan()

        monkeypatch.setattr(brain, "_scan_outdated_episodes", count_scans)
        for _ in range(2):
            assert not reader.read_episode(episode)["has_replaced_source"]
            assert len(reader.recall("pilot", reinforce=False)) == 2
        assert len(scans) == 1

        brain.db.execute("BEGIN")
        brain._insert("draft", "fact", None, replaces=fact)
        assert reader.read_episode(episode)["has_replaced_source"] is True
        brain.db.rollback()
        assert reader.read_episode(episode)["has_replaced_source"] is False
        brain.db.execute("BEGIN")
        assert reader.read_episode(episode)["has_replaced_source"] is False
        new = writer.correct_fact(fact, "pilot Friday")
        # The open read transaction still sees the older SQLite snapshot.
        assert reader.read_episode(episode)["has_replaced_source"] is False
        brain.db.commit()
        assert reader.read_episode(episode)["has_replaced_source"] is True
        late = reader.learn("pilot Monday", "episode", meta=meta)
        assert reader.read_episode(late)["has_replaced_source"] is True
        count = len(scans)
        brain.db.execute("PRAGMA query_only=ON")
        assert [hit["id"] for hit in reader.recall("pilot", reinforce=False)] == [new]
        assert len(scans) == count
    assert brain._episode_cache is None


def test_filtered_recall_evicts_only_external_replacements(tmp_path):
    home = House(tmp_path).apartment("team")
    batches = []

    def encode(batch):
        batches.append(batch)
        return [[1]] * len(batch)

    with Agent(home) as writer, Agent(home, encoder=encode) as reader:
        first = writer.learn("old fact")
        stable = writer.learn("independent fact")
        reader.recall("query")
        second = writer.correct_fact(first, "intermediate fact")
        writer.correct_fact(second, "current fact")
        assert reader.brain.recall("query", kinds=("note",)) == []
        assert set(reader.brain._index._vectors) == {stable}
        reader.recall("query")
        assert batches[-1] == ["query", "current fact"]
        assert "current fact" not in repr(reader.brain._index._vectors)


def test_existing_memory_adds_revision_table_on_open(tmp_path):
    home = House(tmp_path).apartment("team")
    with Agent(home) as agent:
        key = agent.learn("pilot capacity 12")
        agent.brain.db.execute("DROP TABLE fact_revisions")
    with Agent(home, encoder=lambda _: []) as reopened:
        replacement = reopened.correct_fact(key, "pilot capacity 19")
        assert [h["id"] for h in reopened.brain.recall("pilot capacity", kinds=("fact",))] == [
            replacement
        ]
        assert reopened.brain.last_retrieval == "lexical-fallback"


def test_correction_probe_keeps_original_control():
    from brainhouse.retrieval_probe import probe

    baseline = probe()
    revised = probe(corrections=True)
    assert not baseline["corrections"] and revised["corrections"]
    for before, after in zip(baseline["cases"], revised["cases"], strict=True):
        assert (before["query"], before["expected"]) == (after["query"], after["expected"])
        assert "launch" not in after["ranked"]
        if after["expected"] == "update":
            assert before["ranked"][:2] == ["launch", "update"]
            assert after["ranked"][0] == "update"


def _save_reference(agent, key, task, source):
    return agent.learn(
        json.dumps({"task": task, "synthesis": task + " decision"}),
        "episode",
        round_id=key,
        meta={"proposal_sources": [{"id": source, "score": 1}]},
    )


@pytest.mark.parametrize("with_history", [False, True])
@pytest.mark.parametrize("checkpoint", ["recall", "response", "synthesis"])
def test_guard_rejects_reassigned_round_before_publication(tmp_path, with_history, checkpoint):
    from uuid import uuid4

    house = House(tmp_path)
    selected, alternate, current = uuid4(), uuid4(), uuid4()
    events = []
    calls = []

    def reassign():
        # Both rounds have identical text, valid sources and the same roster.
        for member in members:
            db = member.brain.db
            with db:
                db.execute(
                    "DELETE FROM council_rounds WHERE round_id IN (?,?)",
                    (selected.bytes, alternate.bytes),
                )
                db.executemany(
                    "INSERT INTO council_rounds(round_id,episode_id) VALUES (?,?)",
                    [
                        (alternate.bytes, original[member.name]),
                        (selected.bytes, other[member.name]),
                    ],
                )

    def respond(stage, prompt):
        calls.append(stage)
        if (checkpoint == "response" and len(calls) == 1) or (
            checkpoint == "synthesis" and stage == "synthesize"
        ):
            reassign()
        return "pilot"

    def observe(event):
        events.append(event)
        if checkpoint == "recall" and event["stage"] == "recall" and event["agent"] == "east":
            reassign()

    with (
        Agent(house.apartment("east"), respond=respond) as east,
        Agent(house.apartment("west"), respond=respond) as west,
    ):
        members = [east, west]
        original, other = {}, {}
        for agent in members:
            fact = agent.learn("pilot")
            original[agent.name] = _save_reference(agent, selected, "pilot", fact)
            other[agent.name] = _save_reference(agent, alternate, "pilot", fact)
        with pytest.raises(StaleProposal):
            run_council(
                "pilot",
                members,
                arbitrate=respond,
                round_id=current,
                recall_policy=RecallPolicy(episode_round=selected, kinds=("episode",)),
                require_current_sources=True,
                observe=observe,
                history_rosters={selected: members, alternate: members}
                if with_history
                else None,
            )
        assert events[1]["hits"][0]["id"] == original["east"]
        assert events[-1]["stage"] == ("revise" if checkpoint == "synthesis" else "recall")
        assert len(calls) == {"recall": 0, "response": 1, "synthesis": 7}[checkpoint]
        assert all(a.episode_for_round(current) is None for a in members)
        assert (
            read_round_decision(alternate, members, expected_task="pilot", verify_history=True)
            == "pilot decision"
        )


def test_pinned_vote_survives_reopen_and_detects_changed_receipt(tmp_path):
    from uuid import uuid4

    house = House(tmp_path)
    selected, alternate, current, later = (uuid4() for _ in range(4))
    east, west = house.apartment("east"), house.apartment("west")
    events, prompts = [], []

    def respond(stage, prompt):
        prompts.append(prompt)
        return "pilot"

    with Agent(east, respond=respond) as a, Agent(west, respond=respond) as b:
        for agent in (a, b):
            _save_reference(agent, selected, "pilot", agent.learn("pilot"))
        result = run_council(
            "pilot",
            [a, b],
            arbitrate=respond,
            observe=events.append,
            round_id=current,
            recall_policy=RecallPolicy(episode_round=selected),
            require_current_sources=True,
            history_rosters={selected: [a, b]},
        )
        for agent in (a, b):
            _save_reference(agent, later, "pilot", result["episodes"][agent.name])
    with Agent(east) as a, Agent(west) as b:
        assert (
            read_round_decision(current, [a, b], expected_task="pilot", verify_history=True)
            == "pilot"
        )
        for agent in (a, b):
            with agent.brain.db as db:
                db.execute(
                    "UPDATE council_rounds SET round_id=? WHERE round_id=?",
                    (alternate.bytes, selected.bytes),
                )
    with Agent(east) as a, Agent(west) as b:
        assert (
            read_round_decision(alternate, [a, b], expected_task="pilot", verify_history=True)
            == "pilot decision"
        )
        for key in (current, later):
            for strict in (False, True):
                assert (
                    read_round_decision(
                        key, [a, b], expected_task="pilot", verify_history=strict
                    )
                    is None
                )
            record = a.read_episode(a.episode_for_round(key))
            assert record["has_replaced_source"]
            assert record["id"] not in {hit["id"] for hit in a.recall("pilot", reinforce=False)}
            public = json.dumps([record, inspect_round(key, [a, b]), events, prompts, result])
            assert selected.hex not in public and str(selected) not in public
        for agent in (a, b):
            with agent.brain.db as db:
                db.execute(
                    "UPDATE council_rounds SET round_id=? WHERE round_id=?",
                    (selected.bytes, alternate.bytes),
                )
        assert (
            read_round_decision(later, [a, b], expected_task="pilot", verify_history=True)
            == "pilot decision"
        )


@pytest.mark.parametrize("damage", ["missing", "wrong_id", "invalid_round", "wrong_type"])
def test_broken_selected_receipt_does_not_disqualify_independent_facts(tmp_path, damage):
    from uuid import uuid4

    house = House(tmp_path)
    key = uuid4()
    with Agent(house.apartment("east")) as agent:
        fact = agent.learn("pilot")
        source = _save_reference(agent, key, "pilot", fact)
        selected = {
            "missing": [source, key.hex],
            "wrong_id": [fact, key.hex],
            "invalid_round": [source, "0" * 32],
            "wrong_type": None,
        }[damage]
        dependent = agent.learn(
            "pilot decision",
            "episode",
            meta={
                "proposal_sources": [{"id": source, "score": 1}],
                "selected_receipt": selected,
            },
        )
        if damage == "missing":
            assert agent.brain.sources_current((dependent,))
            with agent.brain.db as db:
                db.execute("DELETE FROM council_rounds WHERE episode_id=?", (source,))
        assert not agent.brain.sources_current((dependent,))
        assert agent.brain.sources_current((fact,))
        assert dependent not in {hit["id"] for hit in agent.recall("pilot", reinforce=False)}


@pytest.mark.parametrize("depth", [1, 8, 32, 64])
def test_live_history_read_budget(tmp_path, depth):
    from uuid import uuid4

    class UncachedAgent(Agent):
        """Custom agents take the conservative path at every checkpoint."""

    def measure(cls):
        house = House(tmp_path / cls.__name__)
        reads = []
        events = []
        history = {}

        def reply(stage, prompt):
            return "pilot"

        def member(name):
            agent = cls(
                house.apartment(name),
                respond=reply,
                encoder=lambda batch: [[1.0] for _ in batch],
            )
            original = agent.read_episode

            def read(nid):
                reads.append((name, nid))
                return original(nid)

            agent.read_episode = read
            return agent

        with member("east") as a, member("west") as b:
            refs = [a.learn("pilot"), b.learn("pilot")]
            for index in range(depth):
                key = uuid4()
                history[key] = [a, b]
                for j, agent in enumerate((a, b)):
                    refs[j] = _save_reference(agent, key, f"pilot {index}", refs[j])
            result = run_council(
                "pilot",
                [a, b],
                arbitrate=reply,
                observe=events.append,
                require_current_sources=True,
                history_rosters=history,
                recall_policy=RecallPolicy(kinds=("episode",), prefer_latest_episode=True, k=1),
            )
            assert len(set(reads)) == 2 * depth
            return result, events, len(reads)

    baseline, original, full = measure(UncachedAgent)
    result, events, cached = measure(Agent)
    assert result == baseline and events == original
    print(f"{depth} rounds: {full} full reads, {cached} with reuse")
    assert cached < full
    assert cached <= 8 * depth


@pytest.mark.parametrize("checkpoint", ["recall", "before_skill", "before_respond"])
def test_rolled_back_guard_failure_cannot_be_suppressed(tmp_path, monkeypatch, checkpoint):
    from uuid import uuid4

    house = House(tmp_path)
    prior, current = uuid4(), uuid4()
    events = []

    def respond(stage, prompt):
        return "pilot"

    with (
        Agent(house.apartment("east"), respond=respond) as a,
        Agent(house.apartment("west"), respond=respond) as b,
    ):
        ref = _save_reference(a, prior, "pilot", a.learn("pilot"))
        _save_reference(b, prior, "pilot", b.learn("pilot"))

        def propose(task, *, on_recall, before_skill, before_respond):
            def report():
                on_recall([{"id": ref, "score": 1.0}])

            if checkpoint != "recall":
                report()
            b.brain.db.execute("BEGIN")
            try:
                with pytest.raises(RuntimeError, match="open transaction"):
                    {
                        "recall": report,
                        "before_skill": before_skill,
                        "before_respond": before_respond,
                    }[checkpoint]()
            finally:
                b.brain.db.rollback()
            return "unverified"

        monkeypatch.setattr(a, "propose", propose)
        with pytest.raises(StaleProposal):
            run_council(
                "pilot",
                [a, b],
                arbitrate=respond,
                round_id=current,
                observe=events.append,
                require_current_sources=True,
                history_rosters={prior: [a, b]},
            )
        assert [event["stage"] for event in events] == ["task", "recall"]
        assert a.episode_for_round(current) is b.episode_for_round(current) is None


def test_guard_blocks_partial_council_before_inference_after_restart(tmp_path):
    from uuid import uuid4

    house = House(tmp_path)
    first, last = uuid4(), uuid4()
    calls = []

    def reply(stage, prompt):
        calls.append(stage)
        return "pilot"

    def member(name):
        return Agent(
            house.apartment(name), respond=reply, encoder=lambda batch: [[1.0] for _ in batch]
        )

    def interrupted(name, nid):
        if name == "west":
            raise OSError("interrupted")

    with member("east") as a, member("west") as b, member("north") as c:
        for agent in (a, b, c):
            agent.learn("pilot")
        with pytest.raises(OSError, match="interrupted"):
            run_council(
                "pilot", [a, b, c], arbitrate=reply, round_id=first, on_episode=interrupted
            )

    calls.clear()
    with member("east") as a, member("west") as b, member("north") as c, member("south") as d:
        d.learn("pilot")
        assert a.episode_for_round(first) and b.episode_for_round(first)
        assert c.episode_for_round(first) is None
        assert a.brain.sources_current((a.episode_for_round(first),))
        for rosters in ({}, {first: [a, b]}, {first: [a, b, c]}):
            events = []
            with pytest.raises(StaleProposal, match="history"):
                run_council(
                    "pilot",
                    [a, d],
                    arbitrate=reply,
                    round_id=last,
                    observe=events.append,
                    require_current_sources=True,
                    history_rosters=rosters,
                )
            assert [e["stage"] for e in events] == ["task", "recall"]
            assert not calls
            assert all(agent.episode_for_round(last) is None for agent in (a, d))
        assert not a.read_episode(a.episode_for_round(first))["retired"]
        run_council(
            "pilot",
            [a, d],
            arbitrate=reply,
            round_id=last,
            require_current_sources=True,
            history_rosters={first: [a, b, c]},
            recall_policy=RecallPolicy(kinds=("fact",)),
        )
        assert len(calls) == 7
        assert (
            read_round_decision(
                last, [a, d], expected_task="pilot", verify_history=True, history_rosters={}
            )
            == "pilot"
        )


@pytest.mark.parametrize(
    "change", ["external", "local", "roster", "transaction", "rollback", "unrelated", "none"]
)
def test_guard_follows_earlier_peer_changes_during_review(tmp_path, monkeypatch, change):
    from uuid import uuid4

    house = House(tmp_path)
    first, middle, last = uuid4(), uuid4(), uuid4()

    def reply(stage, prompt):
        return "pilot"

    with (
        Agent(house.apartment("east")) as a,
        Agent(house.apartment("west")) as b,
        Agent(house.apartment("north"), respond=reply) as c,
        Agent(house.apartment("south"), respond=reply) as d,
    ):
        fact = a.learn("pilot")
        _save_reference(a, first, "pilot", fact)
        prior = _save_reference(b, first, "pilot", b.learn("pilot"))
        _save_reference(b, middle, "pilot", prior)
        _save_reference(c, middle, "pilot", c.learn("pilot"))
        d.learn("pilot")
        history = {first: [a, b], middle: [b, c]}
        events = []
        reads = []
        read = a.read_episode

        def count_reads(nid):
            reads.append(nid)
            return read(nid)

        monkeypatch.setattr(a, "read_episode", count_reads)

        def observe(event):
            events.append(event["stage"])
            if event["stage"] != "critique" or events.count("critique") > 1:
                return
            if change == "external":
                with Agent(a.home) as writer:
                    writer.correct_fact(fact, "updated")
            elif change == "local":
                a.correct_fact(fact, "updated")
            elif change == "roster":
                history[first] = [b, c]
            elif change == "transaction":
                a.brain.db.execute("BEGIN")
            elif change == "rollback":
                db = a.brain.db
                db.execute("BEGIN")
                db.execute(
                    "UPDATE nodes SET text='draft' WHERE id=?", (a.episode_for_round(first),)
                )
                db.rollback()
            elif change == "unrelated":
                a.learn("unrelated")

        def run():
            run_council(
                "pilot",
                [c, d],
                arbitrate=reply,
                round_id=last,
                observe=observe,
                require_current_sources=True,
                history_rosters=history,
            )

        if change in ("unrelated", "rollback", "none"):
            run()
            assert events[-1] == "saved"
            assert len(reads) == (1 if change == "none" else 2)
            assert (
                read_round_decision(
                    last,
                    [c, d],
                    expected_task="pilot",
                    verify_history=True,
                    history_rosters=history,
                )
                == "pilot"
            )
            assert len(reads) == (2 if change == "none" else 3)
            return
        if change == "transaction":
            with pytest.raises(RuntimeError, match="open transaction"):
                run()
            a.brain.db.rollback()
        else:
            with pytest.raises(StaleProposal, match="history"):
                run()
        assert events == ["task", "recall", "propose", "recall", "propose", "critique"]
        assert c.episode_for_round(last) is d.episode_for_round(last) is None


def test_history_guard_refuses_unkeyed_episodes_and_invalid_options(tmp_path):
    from uuid import uuid4

    house = House(tmp_path)

    def reply(stage, prompt):
        pytest.fail("unexpected inference")

    with (
        Agent(house.apartment("east"), respond=reply) as a,
        Agent(house.apartment("west"), respond=reply) as b,
    ):
        a.learn("pilot", "episode")
        key = uuid4()
        for mapping, enabled, error in (
            ({}, False, ValueError),
            ([], True, TypeError),
            ({key: [a, b]}, True, ValueError),
            ({}, True, StaleProposal),
        ):
            with pytest.raises(error):
                run_council(
                    "pilot",
                    [a, b],
                    arbitrate=reply,
                    round_id=key,
                    history_rosters=mapping,
                    require_current_sources=enabled,
                )


def test_shared_source_requires_the_non_citing_member_too(tmp_path, monkeypatch):
    from contextlib import ExitStack
    from uuid import uuid4

    house = House(tmp_path)
    first, left, right, last = (uuid4() for _ in range(4))

    def reply(stage, prompt):
        return "pilot: keep the limit"

    with ExitStack() as stack:
        a, b, c, d, extra = [
            stack.enter_context(
                Agent(
                    house.apartment(name),
                    respond=reply,
                    encoder=lambda batch: [[1.0] for _ in batch],
                )
            )
            for name in ("east", "west", "north", "south", "reviewer")
        ]
        for agent in (a, b, c, d, extra):
            agent.learn("pilot")
        history = {first: [a, b, extra], left: [a, c], right: [b, d]}
        for key, members in [*history.items(), (last, [c, d])]:
            run_council(
                "pilot", members, arbitrate=reply, round_id=key, require_current_sources=True
            )
        for agent, parent, child in (
            (a, first, left),
            (b, first, right),
            (c, left, last),
            (d, right, last),
        ):
            refs = agent.episode_sources(agent.episode_for_round(child))
            assert agent.episode_for_round(parent) in [ref["id"] for ref in refs]

        def read(rosters):
            return read_round_decision(
                last,
                [c, d],
                expected_task="pilot",
                verify_history=True,
                history_rosters=rosters,
            )

        omitted = {**history, first: [a, b]}
        assert read_round_decision(first, [a, b], expected_task="pilot") is None
        assert read(omitted) is None
        partial = inspect_round(first, [a, b])
        assert all(row["status"] == "invalid" for row in partial["participants"].values())
        assert "reviewer" not in json.dumps(partial)
        assert read_round_decision(first, [extra, b, a], expected_task="pilot") == reply(
            None, None
        )
        original = extra.read_episode
        visits = []

        def observe(nid):
            visits.append(nid)
            return original(nid)

        monkeypatch.setattr(extra, "read_episode", observe)
        assert read(history) == reply(None, None)
        assert visits == [extra.episode_for_round(first)]
        extra.retire_episode(extra.episode_for_round(first))
        assert read(history) is None
        assert read(omitted) is None


@pytest.mark.parametrize(
    "reviews",
    [
        None,
        "west: pilot",
        [None, "north: pilot"],
        ["west: one", "west: two"],
        ["east: pilot", "north: pilot"],
        ["west: pilot", "other: pilot"],
        ["west", "north: pilot"],
        ["west: pilot\nnorth: pilot"],
    ],
)
def test_invalid_review_labels_cannot_establish_membership(tmp_path, reviews):
    from uuid import uuid4

    house = House(tmp_path)
    key = uuid4()
    with (
        Agent(house.apartment("east")) as east,
        Agent(house.apartment("west")) as west,
        Agent(house.apartment("north")) as north,
    ):
        members = [east, west, north]
        for agent in members:
            fact = agent.learn("pilot")
            data = {"task": "pilot", "synthesis": "approved", "my_final": "pilot"}
            if agent is not east:
                data["critiques_received"] = [
                    other.name + ": pilot" for other in members if agent is not other
                ]
            elif reviews is not None:
                data["critiques_received"] = reviews
            agent.learn(
                json.dumps(data),
                "episode",
                round_id=key,
                meta={"proposal_sources": [{"id": fact, "score": 1}]},
            )
        report = inspect_round(key, members)
        assert report["participants"]["east"]["status"] == "invalid"
        assert report["same_task"] is report["same_synthesis"] is None
        assert read_round_decision(key, members, expected_task="pilot") is None
        now = datetime.now(timezone.utc)
        assert read_decision_at({key: now}, members, expected_task="pilot", cutoff=now) is None


def test_history_checks_original_participants_after_two_handoffs(tmp_path):
    from uuid import uuid4

    house = House(tmp_path)
    first, middle, last, unrelated = (uuid4() for _ in range(4))

    def reply(stage, prompt):
        return "pilot"

    def member(name):
        return Agent(
            house.apartment(name), respond=reply, encoder=lambda batch: [[1.0] for _ in batch]
        )

    with member("east") as a, member("west") as b, member("north") as c, member("south") as d:
        fact = a.learn("pilot 12")
        for agent in (b, c, d):
            agent.learn("pilot")
        for key, members in ((first, [a, b]), (middle, [b, c]), (last, [c, d])):
            run_council(
                "pilot", members, round_id=key, arbitrate=reply, require_current_sources=True
            )
        for agent, parent, child in ((b, first, middle), (c, middle, last)):
            refs = agent.episode_sources(agent.episode_for_round(child))
            assert agent.episode_for_round(parent) in [ref["id"] for ref in refs]

    with member("east") as a, member("west") as b, member("north") as c, member("south") as d:
        for agent in (a, b, c, d):
            agent.brain.db.execute("PRAGMA query_only=ON")
        with member("unused") as unused:
            pass
        history = {first: [a, b], middle: [b, c], unrelated: [unused, a]}

        def read(rosters):
            return read_round_decision(
                last,
                [c, d],
                expected_task="pilot",
                verify_history=True,
                history_rosters=rosters,
            )

        assert read(None) is None
        assert read({middle: [b, c]}) is None
        assert read(history) == "pilot"
        with Agent(a.home) as writer:
            writer.correct_fact(fact, "pilot 3")
        assert read_round_decision(last, [c, d], expected_task="pilot") == "pilot"
        assert read(history) is None
        with pytest.raises(ValueError, match="verify_history"):
            read_round_decision(last, [c, d], expected_task="pilot", history_rosters=history)
        with pytest.raises(ValueError, match="earlier"):
            read({last: [c, d]})
        with pytest.raises(TypeError, match="history_rosters"):
            read([])


def test_history_requires_every_citing_store_and_stable_receipts(tmp_path, monkeypatch):
    from uuid import uuid4

    house = House(tmp_path)
    first, last = uuid4(), uuid4()
    with (
        Agent(house.apartment("aa")) as a,
        Agent(house.apartment("bb")) as b,
        Agent(house.apartment("cc")) as c,
        Agent(house.apartment("dd")) as d,
        Agent(House(tmp_path / "alternate").apartment("aa")) as shadow,
    ):
        for agent in (a, b, c, d, shadow):
            source = _save_reference(agent, first, "earlier", agent.learn("pilot"))
            if agent in (a, b):
                _save_reference(agent, last, "latest", source)

        def read(prior):
            return read_round_decision(
                last,
                [a, b],
                expected_task="latest",
                verify_history=True,
                history_rosters={first: prior},
            )

        assert read([a, b, c, d]) == "latest decision"
        assert read([a, c, d]) is None
        assert read([shadow, b, c, d]) is None
        original = d.read_episode

        def race(nid):
            episode = original(nid)
            with Agent(c.home) as writer:
                writer.retire_episode(writer.episode_for_round(first))
            return episode

        monkeypatch.setattr(d, "read_episode", race)
        assert read([a, b, c, d]) is None


def test_verify_history_follows_alternating_peer_dependencies(tmp_path):
    from uuid import uuid4

    house = House(tmp_path)
    first, second, last = uuid4(), uuid4(), uuid4()
    with Agent(house.apartment("east")) as east, Agent(house.apartment("west")) as west:
        a, b = east.learn("east"), west.learn("west")
        west.learn("offset")
        _save_reference(east, first, "first", a)
        earlier = _save_reference(west, first, "first", b)
        middle = _save_reference(east, second, "second", a)
        _save_reference(west, second, "second", earlier)
        _save_reference(east, last, "last", middle)
        _save_reference(west, last, "last", b)

    with Agent(east.home) as east, Agent(west.home) as west:
        members = [east, west]
        for agent in members:
            agent.brain.db.execute("PRAGMA query_only=ON")
        assert (
            read_round_decision(last, members, expected_task="last", verify_history=True)
            == "last decision"
        )
        with Agent(east.home) as writer:
            writer.retire_episode(writer.episode_for_round(first))
        assert read_round_decision(last, members, expected_task="last") == "last decision"
        assert (
            read_round_decision(last, members, expected_task="last", verify_history=True)
            is None
        )
        with pytest.raises(TypeError, match="verify_history"):
            read_round_decision(last, members, expected_task="last", verify_history=1)


@pytest.mark.parametrize("defect", ["unkeyed", "missing", "cycle", "conflict"])
def test_verify_history_rejects_unconfirmed_dependencies(tmp_path, defect):
    from uuid import uuid4

    house = House(tmp_path)
    parent, last = uuid4(), uuid4()
    with Agent(house.apartment("east")) as east, Agent(house.apartment("west")) as west:
        a, b = east.learn("east"), west.learn("west")
        old = _save_reference(east, None if defect == "unkeyed" else parent, "first", a)
        _save_reference(east, last, "last", old)
        latest = _save_reference(west, last, "last", b)
        if defect == "cycle":
            _save_reference(west, parent, "first", latest)
        elif defect == "conflict":
            _save_reference(west, parent, "different", b)
        assert read_round_decision(last, [east, west], expected_task="last") == "last decision"
        assert (
            read_round_decision(last, [east, west], expected_task="last", verify_history=True)
            is None
        )


@pytest.mark.parametrize("stage", ["skill", "propose", "critique", "revise", "synthesize"])
def test_current_unique_insert(tmp_path, stage):
    from brainhouse.pilot import Reviewer, decide

    house = House(tmp_path)
    events = []
    with (
        Agent(house.apartment("support"), respond=Reviewer()) as a,
        Agent(house.apartment("servers"), respond=Reviewer()) as b,
        Agent(house.apartment("support")) as writer,
    ):
        a.learn("Pilot capacity: 12")
        b.learn("Pilot capacity: 25")

        def insert(*args):
            writer.learn("Pilot capacity: 7")
            return "ok"

        def observe(event):
            events.append(event["stage"])
            if event["stage"] == stage:
                insert()

        if stage == "skill":
            a.add_skill("refresh", insert)
        with pytest.raises(StaleProposal, match="candidate"):
            run_council(
                "Pilot capacity",
                [a, b],
                arbitrate=decide,
                observe=observe,
                recall_policy=RecallPolicy(kinds=("fact",), require_unique=True),
                require_current_sources=True,
            )
        assert events[-1] == ("recall" if stage == "skill" else stage)
        for agent in (a, b):
            assert not agent.brain.db.execute(
                "SELECT 1 FROM nodes WHERE kind='episode'"
            ).fetchone()


@pytest.mark.parametrize("kinds", [("note",), ("fact", "note")])
def test_unique_fact_citation_scope(tmp_path, kinds):
    from uuid import uuid4

    house = House(tmp_path)
    key = uuid4()

    def reply(stage, prompt):
        return "confirmed"

    with (
        Agent(house.apartment("east"), respond=reply) as a,
        Agent(house.apartment("west"), respond=reply) as b,
    ):
        for agent in (a, b):
            agent.learn("Capacity")
            agent.learn("Capacity", "note")
        run_council(
            "Capacity",
            [a, b],
            arbitrate=reply,
            round_id=key,
            recall_policy=RecallPolicy(kinds=kinds),
        )
        for agent in (a, b):
            assert len(agent.episode_sources(agent.episode_for_round(key))) == len(kinds)
        assert read_round_decision(key, [a, b], expected_task="Capacity") == "confirmed"
        assert (
            read_round_decision(
                key, [a, b], expected_task="Capacity", unique_fact=lambda kind, text: True
            )
            is None
        )


@pytest.mark.parametrize("extra", [4, 12])
def test_unique_fact_after_restart(tmp_path, extra):
    from uuid import uuid4
    from brainhouse.pilot import Reviewer, decide

    house = House(tmp_path)
    key = uuid4()
    task = "Pilot capacity"
    stamp = datetime(2030, 1, 1, tzinfo=timezone.utc)

    def capacity(kind, text):
        assert kind == "fact"
        return text.startswith("Pilot capacity: ")

    policy = RecallPolicy(kinds=("fact",), require_unique=True, accept=capacity)
    with (
        Agent(house.apartment("east"), respond=Reviewer()) as a,
        Agent(house.apartment("west"), respond=Reviewer()) as b,
    ):
        a.learn("Pilot capacity: 12")
        b.learn("Pilot capacity: 25")
        run_council(
            task,
            [a, b],
            arbitrate=decide,
            round_id=key,
            recall_policy=policy,
            require_current_sources=True,
        )

    with (
        Agent(house.apartment("east")) as a,
        Agent(house.apartment("west")) as b,
        Agent(house.apartment("east")) as writer,
    ):
        for agent in (a, b):
            agent.brain.db.execute("PRAGMA query_only=ON")
        writer.learn("Pilot budget: 9")
        writer.learn("Pilot capacity: 8", "note")

        def read(predicate):
            return read_round_decision(
                key, [a, b], expected_task=task, verify_history=True, unique_fact=predicate
            )

        def at():
            return read_decision_at(
                {key: stamp},
                [a, b],
                expected_task=task,
                cutoff=stamp,
                unique_fact=policy.accept,
            )

        original = "Invite 12 users."
        assert read(capacity) == original
        assert at() == (key, original)
        assert read(lambda kind, text: False) is None
        assert read(lambda kind, text: text.startswith("Pilot budget:")) is None
        with pytest.raises(TypeError, match="unique_fact"):
            read(lambda kind, text: 1)
        with pytest.raises(TypeError, match="unique_fact"):
            read(False)
        with pytest.raises(TypeError, match="unique_fact"):
            read_decision_at({}, [a, b], expected_task=task, cutoff=stamp, unique_fact=True)
        other = writer.learn(f"Pilot capacity: {extra}")
        assert read(None) == original
        assert read(capacity) is None
        assert at() is None
        writer.correct_fact(other, "Pilot budget: 11")
        assert read(capacity) == original
        assert at() == (key, original)

        def concurrent(kind, text):
            if text == "Pilot capacity: 25":
                writer.learn("Pilot capacity: 3")
            return capacity(kind, text)

        assert read(concurrent) is None
        assert read(capacity) is None


def test_current_unique_partial_save(tmp_path):
    from brainhouse.pilot import Reviewer, decide

    house = House(tmp_path)
    saved = []

    with (
        Agent(house.apartment("support"), respond=Reviewer()) as a,
        Agent(house.apartment("servers"), respond=Reviewer()) as b,
    ):
        a.learn("Pilot capacity: 12")
        b.learn("Pilot capacity: 25")

        def after_save(name, episode_id):
            saved.append(name)
            a.learn("Pilot capacity: 4")

        with pytest.raises(StaleProposal, match="candidate"):
            run_council(
                "Pilot capacity",
                [a, b],
                arbitrate=decide,
                recall_policy=RecallPolicy(require_unique=True),
                require_current_sources=True,
                on_episode=after_save,
            )
        assert saved == ["support"]
        assert not b.brain.db.execute("SELECT 1 FROM nodes WHERE kind='episode'").fetchone()


def test_current_unique_round(tmp_path):
    from uuid import uuid4

    house = House(tmp_path)
    key = uuid4()

    def reply(stage, prompt):
        return "Pilot capacity"

    with (
        Agent(house.apartment("support"), respond=reply) as a,
        Agent(house.apartment("servers"), respond=reply) as b,
    ):
        run_council("Pilot capacity", [a, b], arbitrate=reply, round_id=key)
        result = run_council(
            "Pilot capacity",
            [a, b],
            arbitrate=reply,
            recall_policy=RecallPolicy(
                kinds=("episode",),
                episode_round=key,
                require_episode=True,
                require_unique=True,
            ),
            require_current_sources=True,
            round_id=uuid4(),
        )
        assert result["synthesis"] == "Pilot capacity"


def test_current_unique_scope(tmp_path):
    from brainhouse.pilot import Reviewer, decide

    calls = []

    def accept(kind, text):
        calls.append(text)
        return text.startswith("Pilot capacity:")

    house = House(tmp_path)
    with (
        Agent(house.apartment("support"), respond=Reviewer(), recall_kinds=("fact",)) as a,
        Agent(house.apartment("servers"), respond=Reviewer()) as b,
    ):
        a.learn("Pilot capacity: 12")
        b.learn("Pilot capacity: 25")
        a.add_skill("refresh", lambda task: str(a.learn("Pilot capacity: 7", "note")))
        result = run_council(
            "Pilot capacity",
            [a, b],
            arbitrate=decide,
            recall_policy=RecallPolicy(require_unique=True, accept=accept),
            require_current_sources=True,
        )
        assert result["synthesis"] == "Invite 12 users."
        assert calls == ["Pilot capacity: 12", "Pilot capacity: 25"]


@pytest.mark.parametrize("limits", [(14, 5), (5, 14)])
@pytest.mark.parametrize("fallback", [False, True])
def test_pilot_requires_one_visible_measurement_before_saving(tmp_path, limits, fallback):
    from uuid import uuid4

    from brainhouse.pilot import MissingCapacity, Reviewer, decide

    def unavailable(_):
        raise ValueError

    house = House(tmp_path)
    key = uuid4()
    task = "Pilot capacity"
    with (
        Agent(
            house.apartment("support"),
            respond=Reviewer(),
            encoder=unavailable if fallback else None,
        ) as support,
        Agent(house.apartment("servers"), respond=Reviewer()) as servers,
    ):
        records = [support.learn(f"Pilot capacity: {limit}") for limit in limits]
        servers.learn("Pilot capacity: 25")
        members = [support, servers]
        events = []
        with pytest.raises(MissingCapacity, match="Ambiguous"):
            run_council(task, members, arbitrate=decide, observe=events.append, round_id=key)
        assert [e["stage"] for e in events] == ["task", "recall"]
        assert {h["id"] for h in events[-1]["hits"]} == set(records)
        assert all(a.episode_for_round(key) is None for a in members)
        assert support.brain.last_retrieval == ("lexical-fallback" if fallback else "lexical")

        # The operator confirms that 14 was a budget figure, not the team's capacity.
        support.correct_fact(records[limits.index(14)], "Pilot budget: 14")
        run_council(task, members, arbitrate=decide, round_id=key)
        assert read_round_decision(key, members, expected_task=task) == "Invite 5 users."


@pytest.mark.parametrize(
    "notes", ["14 kg", "14,5", "14.5", "14\nPilot capacity: 14", "5\nPilot capacity: 14"]
)
def test_failed_pilot_proposal_clears_last_measurement(notes):
    from brainhouse.pilot import MissingCapacity, Reviewer

    reviewer = Reviewer()
    assert reviewer("propose", "Pilot capacity: 12") == "cap=12"
    with pytest.raises(MissingCapacity):
        reviewer("propose", "Pilot capacity: " + notes)
    with pytest.raises(ValueError, match="No measurement"):
        reviewer("critique", "")
    assert reviewer("propose", "Pilot capacity: 0") == "cap=0"


@pytest.mark.parametrize("limits", [(14, 5), (5, 14), (5, 5)])
def test_unique_policy_checks_before_top_one_and_skills(tmp_path, limits):
    from unittest.mock import Mock
    from brainhouse.pilot import Reviewer, decide

    encoder = Mock(side_effect=ValueError)
    skill = Mock(return_value="ok")
    policy = RecallPolicy(
        kinds=("fact",),
        accept=lambda kind, text: text.startswith("Pilot capacity: "),
        require_unique=True,
    )
    house = House(tmp_path)
    with (
        Agent(
            house.apartment("support"), respond=Reviewer(), recall_k=1, encoder=encoder
        ) as first,
        Agent(house.apartment("servers"), respond=Reviewer()) as second,
    ):
        first.add_skill("check", skill)
        first.learn("Pilot capacity: 2", "note")
        records = [first.learn(f"Pilot capacity: {n}") for n in limits]
        second.learn("Pilot capacity: 25")
        events = []
        before = first.brain.db.total_changes
        with pytest.raises(EvidenceUnavailable, match="exactly one"):
            run_council(
                "Pilot capacity",
                [first, second],
                arbitrate=decide,
                observe=events.append,
                recall_policy=policy,
            )
        assert [e["stage"] for e in events] == ["task"]
        assert first.brain.db.total_changes == before
        encoder.assert_not_called()
        skill.assert_not_called()

        first.correct_fact(records[0], "Pilot budget: 14")
        result = run_council(
            "Pilot capacity", [first, second], arbitrate=decide, recall_policy=policy
        )
        assert result["synthesis"] == f"Invite {limits[1]} users."
        refs = first.episode_sources(result["episodes"]["support"])
        assert [h["id"] for h in refs] == [records[1]]
        assert first.brain.last_retrieval == "lexical-fallback"
        skill.assert_called_once()


@pytest.mark.parametrize("reinforce", [False, True])
def test_unique_lookup_detects_peer_insert_during_encoding(tmp_path, reinforce):
    home = House(tmp_path).apartment("reader")
    with Agent(home) as peer:
        peer.learn("Pilot capacity: 5")

        def encode(batch):
            peer.learn("Pilot capacity: 14")
            return [[1]] * len(batch)

        with Agent(home, encoder=encode) as reader:
            with pytest.raises(EvidenceUnavailable, match="changed"):
                reader.recall("Pilot capacity", k=1, require_unique=True, reinforce=reinforce)
            assert not reader.brain.db.in_transaction
            assert reader.brain.db.execute("SELECT energy FROM nodes").fetchall() == [
                (1,),
                (1,),
            ]


@pytest.mark.parametrize("reinforce", [True, False])
def test_required_episode_must_fit_alongside_facts(tmp_path, reinforce):
    from unittest.mock import Mock
    from uuid import uuid4

    key = uuid4()
    with pytest.raises(ValueError, match="episode_round"):
        RecallPolicy(require_episode=True)
    with pytest.raises(TypeError, match="require_episode"):
        RecallPolicy(episode_round=key, require_episode=1)
    skill, respond = Mock(return_value="ok"), Mock(return_value="done")
    with Agent(House(tmp_path).apartment("support"), respond=respond) as a:
        fact = a.learn("pilot")
        vote = _save_reference(a, key, "pilot", fact)
        a.add_skill("count", skill)

        def weights():
            return a.brain.db.execute("SELECT id,energy FROM nodes ORDER BY id").fetchall()

        before = weights()
        with pytest.raises(ValueError, match="episode_round"):
            a.recall("pilot", require_episode=True)
        for options in (
            {"k": 0},
            {"k": 1, "min_facts": 1},
            {"kinds": ["fact"]},
            {"accept": lambda kind, text: kind == "fact"},
            {"require_unique": True},
        ):
            with pytest.raises(EvidenceUnavailable):
                a.propose(
                    "pilot",
                    recall_policy=RecallPolicy(
                        episode_round=key, require_episode=True, reinforce=reinforce, **options
                    ),
                )
            assert weights() == before and not a.brain.db.in_transaction
        respond.assert_not_called()
        skill.assert_not_called()
        seen = []
        assert (
            a.propose(
                "pilot",
                on_recall=seen.extend,
                recall_policy=RecallPolicy(
                    k=2,
                    min_facts=1,
                    require_episode=True,
                    episode_round=key,
                    reinforce=reinforce,
                ),
            )
            == "done"
        )
        assert {hit["id"] for hit in seen} == {fact, vote}
        assert (weights() != before) == reinforce
        skill.assert_called_once()
        respond.assert_called_once()


def test_required_round_cannot_bypass_semantic_floor(tmp_path):
    from uuid import uuid4

    key = uuid4()

    def encode(batch):
        return [[0, 1] if line.startswith("{") else [1, 0] for line in batch]

    with Agent(House(tmp_path).apartment("reader"), encoder=encode, semantic_floor=0.5) as a:
        fact = a.learn("pilot")
        _save_reference(a, key, "pilot", fact)
        assert [r["id"] for r in a.recall("pilot", episode_round=key, reinforce=False)] == [
            fact
        ]
        with pytest.raises(EvidenceUnavailable):
            a.recall("pilot", episode_round=key, require_episode=True)
        assert a.brain.last_retrieval == "semantic"
        assert a.brain.db.execute("SELECT MAX(energy) FROM nodes").fetchone() == (1.0,)


@pytest.mark.parametrize("when", ["after_preflight", "during_recall", "observer", "skill"])
def test_required_vote_can_disappear_before_response(tmp_path, when):
    from unittest.mock import Mock
    from uuid import uuid4

    house = House(tmp_path)
    key = uuid4()
    skill, respond = Mock(return_value="ok"), Mock(return_value="done")
    with (
        Agent(house.apartment("east"), respond=respond) as a,
        Agent(house.apartment("west")) as b,
    ):
        vote = _save_reference(a, key, "pilot", a.learn("pilot"))
        _save_reference(b, key, "pilot", b.learn("pilot"))
        assert read_round_decision(key, [a, b], expected_task="pilot", verify_history=True)
        if when == "after_preflight":
            a.retire_episode(vote)

        def accept(kind, text):
            if when == "during_recall" and kind == "episode":
                a.retire_episode(vote)
            return True

        def observe(hits):
            if when == "observer":
                a.retire_episode(vote)

        def first(task):
            if when == "skill":
                a.retire_episode(vote)
            return "ok"

        a.add_skill("first", first)
        a.add_skill("second", skill)
        with pytest.raises(EvidenceUnavailable):
            a.propose(
                "pilot",
                on_recall=observe,
                recall_policy=RecallPolicy(
                    episode_round=key, require_episode=True, accept=accept
                ),
            )
        skill.assert_not_called()
        respond.assert_not_called()


def test_unique_lookup_cannot_relax_threshold_or_agent_limits(tmp_path):
    from unittest.mock import Mock

    with pytest.raises(TypeError, match="require_unique"):
        RecallPolicy(require_unique=1)
    respond = Mock()
    with Agent(House(tmp_path).apartment("reader"), respond=respond, lexical_floor=1) as agent:
        with pytest.raises(EvidenceUnavailable):
            agent.recall("limit", require_unique=True)
        agent.learn("limit")
        before = agent.brain.db.total_changes
        for options in ({}, {"k": 0}, {"kinds": []}, {"accept": lambda *_: False}):
            with pytest.raises(EvidenceUnavailable):
                agent.propose(
                    "limit", recall_policy=RecallPolicy(require_unique=True, **options)
                )
        with pytest.raises(TypeError, match="require_unique"):
            agent.recall("limit", require_unique="yes")
        respond.assert_not_called()
        assert agent.brain.db.total_changes == before


@pytest.mark.parametrize("order", list(permutations(range(3))))
def test_event_time_independent_of_insertion_and_mapping_order(tmp_path, order):
    from uuid import uuid4

    house = House(tmp_path)
    keys = [uuid4() for _ in order]
    start = datetime(2030, 1, 1, tzinfo=timezone.utc)
    times = [start + timedelta(hours=i) for i in range(3)]
    timeline = {keys[i]: times[i] for i in reversed(order)}
    task = "Pilot capacity"
    with Agent(house.apartment("east")) as a, Agent(house.apartment("west")) as b:
        members = [a, b]
        for agent, sequence in ((a, order), (b, reversed(order))):
            fact = agent.learn(task)
            for i in sequence:
                agent.learn(
                    json.dumps(dict(task=task, synthesis=str(i))),
                    "episode",
                    round_id=keys[i],
                    meta={"proposal_sources": [{"id": fact, "score": 1}]},
                )

        def read(events, when):
            return read_decision_at(events, members, expected_task=task, cutoff=when)

        before = [m.brain.db.total_changes for m in members]
        assert read(timeline, start - timedelta(seconds=1)) is None
        assert read({}, start) is None
        for i in range(3):
            assert read(timeline, times[i]) == (keys[i], str(i))
            assert read(timeline, times[i] + timedelta(minutes=59)) == (keys[i], str(i))
        offset = timezone(timedelta(hours=-5))
        assert read(timeline, times[1].astimezone(offset)) == (keys[1], "1")
        assert read(timeline | {uuid4(): None}, times[2]) is None
        assert read(timeline | {keys[1]: times[2].astimezone(offset)}, times[2]) is None
        assert read(timeline | {keys[0]: times[1]}, times[2]) == (keys[2], "2")
        assert (
            read(
                timeline | {uuid4(): times[2] + timedelta(hours=1)},
                times[2] + timedelta(days=1),
            )
            is None
        )
        assert (
            read_decision_at(timeline, members, expected_task="other", cutoff=times[2]) is None
        )
        with pytest.raises(ValueError, match="timezone"):
            read(timeline, start.replace(tzinfo=None))
        with pytest.raises(ValueError, match="timezone"):
            read(timeline | {keys[0]: start.replace(tzinfo=None)}, times[2])
        assert [m.brain.db.total_changes for m in members] == before
        b.retire_episode(b.episode_for_round(keys[2]))
        assert read(timeline, times[2]) is None
        assert read(timeline, times[1]) == (keys[1], "1")


def test_event_time_rejects_future_or_undated_dependencies(tmp_path):
    from uuid import uuid4

    house = House(tmp_path)
    first, second = uuid4(), uuid4()
    start = datetime(2030, 1, 1, tzinfo=timezone.utc)
    later = start + timedelta(hours=1)
    with Agent(house.apartment("east")) as a, Agent(house.apartment("west")) as b:
        for agent in (a, b):
            source = agent.learn("pilot")
            for key, answer in ((first, "one"), (second, "two")):
                source = agent.learn(
                    json.dumps(dict(task="pilot", synthesis=answer)),
                    "episode",
                    round_id=key,
                    meta={"proposal_sources": [{"id": source, "score": 1}]},
                )

        def read(events):
            return read_decision_at(events, [a, b], expected_task="pilot", cutoff=later)

        assert read({first: start, second: later}) == (second, "two")
        assert read({second: later}) is None
        assert read({first: later + timedelta(hours=1), second: later}) is None
        a.correct_fact(1, "updated pilot")
        assert read({first: start, second: later}) is None


def test_event_time_checks_receipts_after_reopening_pilot_stores(tmp_path):
    from uuid import uuid4

    from brainhouse.pilot import Reviewer, decide

    house = House(tmp_path)
    task = "Pilot capacity"
    times = {}
    start = datetime(2030, 1, 1, tzinfo=timezone.utc)
    for i, limit in enumerate((12, 8, 4)):
        with (
            Agent(house.apartment("east"), respond=Reviewer()) as a,
            Agent(house.apartment("west"), respond=Reviewer()) as b,
        ):
            a.learn(f"Pilot capacity: {limit}")
            if not i:
                b.learn("Pilot capacity: 25")
            key = uuid4()
            times[key] = start + timedelta(hours=i)
            policy = RecallPolicy(
                kinds=("fact",),
                accept=lambda kind, text, n=limit: (
                    text in {f"Pilot capacity: {n}", "Pilot capacity: 25"}
                ),
                require_unique=True,
            )
            run_council(task, [a, b], arbitrate=decide, round_id=key, recall_policy=policy)

    with Agent(house.apartment("east")) as a, Agent(house.apartment("west")) as b:

        def read(events):
            return read_decision_at(
                events, [a, b], expected_task=task, cutoff=max(times.values())
            )

        before = [m.brain.db.total_changes for m in (a, b)]
        assert read(times) == (key, "Invite 4 users.")
        for omitted in times:
            assert read({k: t for k, t in times.items() if k != omitted}) is None
        assert [m.brain.db.total_changes for m in (a, b)] == before

        for member in (a, b):
            member.learn(json.dumps({"task": "Other pilot"}), "episode", round_id=uuid4())
        assert read(times) == (key, "Invite 4 users.")
        # Only the second member has a receipt from a partially saved vote.
        b.learn(json.dumps({"task": task}), "episode", round_id=uuid4())
        assert read(times) is None
        assert read_round_decision(key, [a, b], expected_task=task) == "Invite 4 users."


@pytest.mark.parametrize("extra", ["malformed", "retired", "concurrent"])
def test_unlisted_receipt_blocks_event_lookup(tmp_path, monkeypatch, extra):
    from uuid import uuid4

    house = House(tmp_path)
    vote = uuid4()
    stamp = datetime(2030, 1, 1, tzinfo=timezone.utc)
    text = json.dumps({"task": "pilot", "synthesis": "confirmed"})
    with (
        Agent(house.apartment("east")) as a,
        Agent(house.apartment("west")) as b,
        Agent(a.home) as writer,
    ):
        for agent in (a, b):
            fact = agent.learn("pilot")
            agent.learn(
                text,
                "episode",
                round_id=vote,
                meta={"proposal_sources": [{"id": fact, "score": 1}]},
            )
        if extra == "concurrent":
            read = b.read_episode

            def save_during_read(episode_id):
                writer.learn(text, "episode", round_id=uuid4())
                return read(episode_id)

            monkeypatch.setattr(b, "read_episode", save_during_read)
        elif extra == "retired":
            writer.retire_episode(writer.learn(text, "episode", round_id=uuid4()))
        else:
            writer.learn('{"task":"pilot","task":"other"}', "episode", round_id=uuid4())
        assert (
            read_decision_at({vote: stamp}, [a, b], expected_task="pilot", cutoff=stamp) is None
        )


def test_time_lookup_decodes_only_selected_and_unlisted_episode_text(tmp_path):
    from uuid import uuid4

    start = datetime(2030, 1, 1, tzinfo=timezone.utc)
    times = {uuid4(): start + timedelta(hours=i) for i in range(16)}
    latest = max(times, key=times.get)
    house = House(tmp_path)
    decoded = []

    def decode(raw):
        if raw.startswith(b'{"task":'):
            decoded.append(json.loads(raw)["task"])
        return raw.decode()

    with Agent(house.apartment("east")) as a, Agent(house.apartment("west")) as b:
        for agent in (a, b):
            fact = agent.learn("pilot")
            for i, key in enumerate(times):
                agent.learn(
                    json.dumps(dict(task="pilot", synthesis=str(i))),
                    "episode",
                    round_id=key,
                    meta={"proposal_sources": [{"id": fact, "score": 1}]},
                )
        a.learn(json.dumps(dict(task="other")), "episode", round_id=uuid4())
        for agent in (a, b):
            agent.brain.db.text_factory = decode

        assert read_decision_at(times, [a, b], expected_task="pilot", cutoff=times[latest]) == (
            latest,
            "15",
        )
        assert sorted(decoded) == ["other", "pilot", "pilot"]

        # A dangling receipt must still block the read, even without an episode body.
        with b.brain.db:
            b.brain.db.execute("INSERT INTO council_rounds VALUES (?, ?)", (uuid4().bytes, 999))
        assert (
            read_decision_at(times, [a, b], expected_task="pilot", cutoff=times[latest]) is None
        )


@pytest.mark.parametrize("latest", [False, True])
def test_council_tracks_exact_copy_after_restart(tmp_path, latest):
    from uuid import uuid4

    house = House(tmp_path)
    first, second, third = uuid4(), uuid4(), uuid4()

    def reply(stage, prompt):
        return "pilot"

    def member(name):
        return Agent(
            house.apartment(name), respond=reply, encoder=lambda batch: [[1.0] for _ in batch]
        )

    with member("east") as a, member("west") as b:
        b.learn("unrelated", "note")
        for agent in (a, b):
            agent.learn("pilot")
        for key in (first, second):
            run_council(
                "pilot",
                [a, b],
                round_id=key,
                arbitrate=reply,
                recall_policy=RecallPolicy(kinds=("fact",)),
                require_current_sources=True,
            )
            if key == first:
                for agent in (a, b):
                    agent.recall("pilot", 1, kinds=("episode",))

    with member("east") as a, member("west") as b:
        events = []
        chosen, other = (second, first) if latest else (first, second)
        run_council(
            "pilot",
            [a, b],
            round_id=third,
            arbitrate=reply,
            observe=events.append,
            recall_policy=RecallPolicy(kinds=("episode",), k=1, prefer_latest_copy=latest),
            require_current_sources=True,
        )
        recalls = {e["agent"]: e["hits"] for e in events if e["stage"] == "recall"}
        for name, agent in (("east", a), ("west", b)):
            refs = agent.episode_sources(agent.episode_for_round(third))
            assert refs == recalls[name]
            assert [ref["id"] for ref in refs] == [agent.episode_for_round(chosen)]
        b.retire_episode(b.episode_for_round(other))
        assert (
            read_round_decision(third, [a, b], expected_task="pilot", verify_history=True)
            == "pilot"
        )
        a.retire_episode(a.episode_for_round(chosen))
        assert (
            read_round_decision(third, [a, b], expected_task="pilot", verify_history=True)
            is None
        )
        assert a.read_episode(a.episode_for_round(third))["has_replaced_source"] is True
        assert b.read_episode(b.episode_for_round(third))["has_replaced_source"] is False
        assert a.episode_sources(a.episode_for_round(third)) == recalls["east"]
