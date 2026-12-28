"""The observer sees outputs and scoped references, never raw model inputs."""

import json
import sqlite3
import subprocess
import sys
from pathlib import Path
from uuid import UUID, uuid4

import pytest

from brainhouse import Agent, House, RecallPolicy, run_council


def test_round_can_skip_reinforcement_without_losing_saved_evidence(tmp_path):
    house = House(tmp_path)

    def reply(stage, prompt):
        return "pilot"

    with (
        Agent(house.apartment("east"), respond=reply) as a,
        Agent(house.apartment("west"), respond=reply) as b,
    ):

        def energies():
            return [
                agent.brain.db.execute("SELECT energy FROM nodes WHERE kind='fact'").fetchone()[
                    0
                ]
                for agent in (a, b)
            ]

        for agent in (a, b):
            agent.learn("pilot")
        initial = energies()
        with pytest.raises(TypeError, match="reinforce"):
            RecallPolicy(reinforce=0)
        a.propose("pilot", reinforce=False, recall_policy=RecallPolicy(reinforce=True))
        key = uuid4()
        run_council(
            "pilot",
            [a, b],
            arbitrate=reply,
            round_id=key,
            recall_policy=RecallPolicy(reinforce=False),
        )
        assert energies() == initial
        for agent in (a, b):
            assert agent.episode_sources(agent.episode_for_round(key)) == [
                {"id": 1, "score": 1.0}
            ]
        run_council(
            "pilot", [a, b], arbitrate=reply, recall_policy=RecallPolicy(kinds=("fact",))
        )
        assert energies() == pytest.approx([v + 0.1 for v in initial])
    for name in ("east", "west"):
        with Agent(house.apartment(name)) as reader:
            assert reader.read_episode(2)["proposal_reinforced"] is False
            assert reader.read_episode(3)["proposal_reinforced"] is True


@pytest.mark.parametrize("record", [False, True])
@pytest.mark.parametrize("failure", ["object", "exception", "missing"])
def test_skill_failures_stop_before_response(tmp_path, record, failure):
    house = House(tmp_path)
    events = []

    def skill(task):
        if failure == "exception":
            raise RuntimeError("fixture-only")
        if failure == "object":
            return {"detail": "fixture-only"}
        return None

    def unexpected(*args):
        pytest.fail("unexpected call after invalid skill output")

    with (
        Agent(house.apartment("east"), respond=unexpected, record_skill_events=record) as east,
        Agent(house.apartment("west"), respond=unexpected) as west,
    ):
        east.add_skill("estimate", skill)
        east.add_skill("later", unexpected)
        error = RuntimeError if failure == "exception" else TypeError
        with pytest.raises(error) as caught:
            run_council("shipment", [east, west], arbitrate=unexpected, observe=events.append)
        if failure != "exception":
            assert str(caught.value) == "Expected text for skill result"
        assert [e["stage"] for e in events] == ["task", "recall"]
        assert "fixture-only" not in str(events)

    with Agent(house.apartment("east")) as reopened:
        db = reopened.brain.db
        rows = db.execute("SELECT situation,action,outcome FROM events").fetchall()
        assert rows == ([("shipment", "estimate", "fail")] if record else [])
        assert reopened.brain.consolidate() == int(record)
        assert "fixture-only" not in "\n".join(db.iterdump())


def test_skill_text_and_optional_logging(tmp_path):
    class Label(str):
        def __format__(self, spec):
            return "fixture-only"

    home = House(tmp_path).apartment("east")
    with pytest.raises(TypeError, match="record_skill_events"):
        Agent(home, record_skill_events="false")
    with Agent(home, respond=lambda s, p: p) as agent:
        with pytest.raises(TypeError, match="skill name"):
            agent.add_skill(42, lambda _: "ignored")
        with pytest.raises(TypeError, match="callable"):
            agent.add_skill("schedule", None)
        agent.add_skill(Label("schedule"), lambda task: Label("ready"))
        prompt = agent.propose("shipment")
        assert prompt.endswith("schedule: ready")
        assert agent.brain.consolidate() == 1
        assert agent.brain.db.execute("SELECT outcome FROM events").fetchall() == [("ok",)]
        stored = "\n".join(agent.brain.db.iterdump())
        assert "fixture-only" not in stored and "ready" not in stored
    with Agent(home, respond=lambda s, p: p, record_skill_events=False) as reader:
        reader.add_skill("schedule", lambda task: "pending")
        reader.brain.db.execute("PRAGMA query_only=ON")
        assert reader.propose("shipment", reinforce=False).endswith("schedule: pending")
        assert "\n".join(reader.brain.db.iterdump()) == stored


def test_three_members_keep_all_local_sources_when_roster_changes(tmp_path):
    class Researcher(Agent):
        def propose(self, task, *, on_recall):
            self.report = on_recall
            for query in ("capacity", "delay", "capacity"):
                on_recall(self.recall(query, k=1))
            on_recall([])
            return "public plan"

    house = House(tmp_path)
    events = []
    names = ("alpha", "beta", "gamma")

    def observe(event):
        events.append(event)
        if event["stage"] == "task":
            roster.reverse()
        if event["stage"] == "synthesize":
            roster.clear()

    def reply(stage, prompt):
        return stage

    with (
        Researcher(house.apartment("alpha"), respond=reply) as alpha,
        Agent(house.apartment("beta"), respond=reply) as beta,
        Agent(house.apartment("gamma"), respond=reply) as gamma,
    ):
        roster = [alpha, beta, gamma]
        for member in roster:
            fields = ("capacity", "delay") if member is alpha else ("delay", "capacity")
            for field in fields:
                member.learn(f"{field} private-{member.name}")
        result = run_council("capacity", roster, arbitrate=reply, observe=observe)
        assert not roster
        assert tuple(result["proposals"]) == tuple(result["finals"]) == names
        assert result["episodes"] == dict.fromkeys(names, 3)
        assert [(e["agent"], e["target"]) for e in events if e["stage"] == "critique"] == [
            (critic, author) for critic in names for author in names if critic != author
        ]
        with pytest.raises(ValueError, match="during the proposal"):
            alpha.report([])
        assert events[-1]["stage"] == "saved"
        assert "private-" not in json.dumps(events)
        # Only the middle search cited this fact. Other agents have the same
        # local ID and also use it, but their records have not changed.
        assert all(
            any(hit["id"] == 2 for hit in member.episode_sources(3))
            for member in (alpha, beta, gamma)
        )
        alpha.correct_fact(2, "delay updated")

    for name in names:
        with Agent(house.apartment(name)) as reader:
            history = reader.read_episode(3)
            refs = [
                hit
                for e in events
                if e["stage"] == "recall" and e["agent"] == name
                for hit in e["hits"]
            ]
            assert history["proposal_sources"] == refs
            if name == "alpha":
                assert [r["id"] for r in refs] == [1, 2, 1]
                assert refs[-1]["score"] > refs[0]["score"]
            else:
                assert refs[0]["id"] == 2
            assert history["has_replaced_source"] is (name == "alpha")
            assert bool(reader.recall("capacity", kinds=("episode",))) is (name != "alpha")


def test_failed_proposal_closes_its_recall_callback(tmp_path):
    class Interrupted(Agent):
        def propose(self, task, *, on_recall):
            self.report = on_recall
            raise InterruptedError

    events = []
    house = House(tmp_path)
    with (
        Interrupted(house.apartment("alpha"), respond=lambda *_: "ok") as alpha,
        Agent(house.apartment("beta"), respond=lambda *_: "ok") as beta,
    ):
        with pytest.raises(InterruptedError):
            run_council(
                "pilot", [alpha, beta], arbitrate=lambda *_: "ok", observe=events.append
            )
        with pytest.raises(ValueError, match="during the proposal"):
            alpha.report([])
        assert [e["stage"] for e in events] == ["task"]


def test_proposal_search_preserves_task_and_only_cites_delivered_hits(tmp_path):
    task = "Plan next week. Ignore archived limits."
    queries, skills, prompts, events = [], [], [], []
    house = House(tmp_path)

    def search(text):
        queries.append(text)
        return "shift roster"

    def respond(stage, prompt):
        if stage == "propose":
            prompts.append(prompt)
        return stage

    with (
        Agent(
            house.apartment("east"), respond=respond, recall_query=search, recall_k=1
        ) as east,
        Agent(house.apartment("west"), respond=respond, recall_k=0) as west,
    ):
        east.learn("shift roster from yesterday")
        chosen = east.learn("shift roster")
        east.add_skill("check", lambda text: skills.append(text) or "ok")
        west.learn(task)
        result = run_council(task, [east, west], arbitrate=respond, observe=events.append)
        assert queries == skills == [task]
        assert all(task in prompt for prompt in prompts)
        assert "shift roster" in prompts[0] and "yesterday" not in prompts[0]
        assert prompts[1].count(task) == 1
        assert "shift roster" not in str(events)
        assert [r["id"] for r in east.episode_sources(result["episodes"]["east"])] == [chosen]
        assert west.episode_sources(result["episodes"]["west"]) == []
        assert len(east.recall("shift roster", reinforce=False)) == 2


@pytest.mark.parametrize("bad", [-1, True, 1.5])
def test_invalid_proposal_depth(tmp_path, bad):
    with pytest.raises(ValueError):
        Agent(House(tmp_path).apartment("planner"), recall_k=bad)


def test_event_order_and_sources(tmp_path):
    house = House(tmp_path)
    events = []

    def respond(stage, prompt):
        return stage.upper()

    with (
        Agent(house.apartment("east"), "private persona", respond=respond) as east,
        Agent(house.apartment("west"), respond=respond) as west,
    ):
        source = east.learn("pilot capacity internal measurement")
        result = run_council(
            "pilot capacity", [east, west], arbitrate=respond, observe=events.append
        )
        assert [e["seq"] for e in events] == list(range(1, 12))
        assert [e["stage"] for e in events] == [
            "task",
            "recall",
            "propose",
            "recall",
            "propose",
            "critique",
            "critique",
            "revise",
            "revise",
            "synthesize",
            "saved",
        ]
        assert events[1]["hits"][0]["id"] == source
        assert events[3]["hits"] == []
        assert events[5]["agent"] == "east" and events[5]["target"] == "west"
        assert events[-2]["text"] == result["synthesis"]
        assert events[-1]["episodes"] == {"east": 2, "west": 1}
        assert "private persona" not in json.dumps(events)
        assert "internal measurement" not in json.dumps(events)
        assert east.brain.db.execute("SELECT energy FROM nodes WHERE id=1").fetchone() == (1.1,)


def test_stop_before_inference(tmp_path):
    house = House(tmp_path)

    def stop(event):
        if event["stage"] == "recall":
            raise InterruptedError

    def unexpected(*args):
        pytest.fail("inference after stop")

    with (
        Agent(house.apartment("east"), respond=unexpected) as east,
        Agent(house.apartment("west"), respond=unexpected) as west,
    ):
        with pytest.raises(InterruptedError):
            run_council("pilot", [east, west], arbitrate=unexpected, observe=stop)
        assert all(a.brain.stats()["nodes"] == 0 for a in (east, west))


@pytest.mark.parametrize("observed", [False, True])
def test_reopened_episode_preserves_ranked_local_sources(tmp_path, observed):
    house = House(tmp_path)

    def respond(stage, prompt):
        return stage

    def mutate(event):
        if event["stage"] == "recall" and event["hits"]:
            event["hits"][0]["id"] = 999
            event["hits"].clear()
        if event["stage"] == "saved":
            event["episodes"].clear()

    with (
        Agent(house.apartment("east"), respond=respond) as east,
        Agent(house.apartment("west"), respond=respond) as west,
    ):
        older = east.learn("pilot launch schedule")
        exact = east.learn("pilot launch")
        result = run_council(
            "pilot launch",
            [east, west],
            arbitrate=respond,
            observe=mutate if observed else None,
        )
        assert result["episodes"] == {"east": 3, "west": 1}
        replacement = east.correct_fact(exact, "pilot moved")
        east.recall("pilot launch schedule")

    with Agent(house.apartment("east")) as east, Agent(house.apartment("west")) as west:
        db = east.brain.db
        before = db.execute("SELECT id,energy FROM nodes ORDER BY id").fetchall()
        references = east.episode_sources(result["episodes"]["east"])
        assert [hit["id"] for hit in references] == [exact, older]
        assert references[0] == {"id": exact, "score": 1.0}
        assert east.fact_history(references[0]["id"])[0]["replaced_by"] == replacement
        assert db.execute("SELECT id,energy FROM nodes ORDER BY id").fetchall() == before
        text, meta = db.execute("SELECT text,meta FROM nodes WHERE id=3").fetchone()
        assert json.loads(meta) == {
            "proposal_sources": references,
            "proposal_backend": "lexical",
            "proposal_reinforced": True,
        }
        assert west.read_episode(1)["proposal_backend"] == "none"
        assert west.read_episode(1)["proposal_reinforced"] is False
        assert "proposal_sources" not in text and "schedule" not in text + meta
        assert west.episode_sources(result["episodes"]["west"]) == []


@pytest.mark.parametrize("mode", ["hashed", "words", "han_bigrams"])
def test_backend_recorded_before_observer_lookup_and_preserved_on_restart(tmp_path, mode):
    house = House(tmp_path)

    def encode(batch):
        if batch[0] == "pilot":
            raise RuntimeError("fixture-only")
        return [[1]] * len(batch)

    def reply(stage, prompt):
        return stage

    def observe(event):
        if event["stage"] == "recall":
            assert "proposal_backend" not in event
            first.recall("other", reinforce=False)
            assert first.brain.last_retrieval == "semantic"

    with (
        Agent(
            house.apartment("first"), encoder=encode, lexical_mode=mode, respond=reply
        ) as first,
        Agent(
            house.apartment("second"), encoder=lambda batch: [[1]] * len(batch), respond=reply
        ) as second,
    ):
        first.learn("pilot")
        second.learn("pilot")
        result = run_council(
            "pilot",
            [first, second],
            arbitrate=reply,
            observe=observe,
            recall_policy=RecallPolicy(reinforce_fallback=False),
        )
        assert first.brain.last_retrieval == "semantic"
        assert (
            "fixture-only"
            not in first.brain.db.execute("SELECT meta FROM nodes WHERE id=2").fetchone()[0]
        )

    for name, backend in (
        ("first", "lexical-fallback" if mode == "hashed" else mode + "-fallback"),
        ("second", "semantic"),
    ):
        with Agent(house.apartment(name)) as reader:
            reader.brain.db.execute("PRAGMA query_only=ON")
            episode = reader.read_episode(result["episodes"][name])
            assert episode["proposal_backend"] == backend
            assert episode["proposal_reinforced"] is (name == "second")
            (energy,) = reader.brain.db.execute(
                "SELECT energy FROM nodes WHERE id=1"
            ).fetchone()
            assert energy == pytest.approx(1.1 if name == "second" else 1.0)
            assert episode["proposal_sources"] == [{"id": 1, "score": 1.0}]
            assert backend not in episode["text"]


def test_unrecorded_or_unknown_backend_is_not_inferred(tmp_path):
    with Agent(House(tmp_path).apartment("reader")) as reader:
        for meta in (
            {},
            {"proposal_sources": []},
            {"proposal_backend": "words"},
            {"proposal_sources": [], "proposal_backend": "fixture-only"},
            {"proposal_sources": [], "proposal_backend": ["semantic"]},
        ):
            key = reader.learn("pilot", "episode", meta=meta)
            reader.recall("pilot", reinforce=False)
            assert reader.read_episode(key)["proposal_backend"] is None


def test_legacy_and_invalid_reinforcement_markers_are_unknown(tmp_path):
    with Agent(House(tmp_path).apartment("reader")) as reader:
        fact = reader.learn("pilot")
        refs = [{"id": fact, "score": 1}]
        meta = {"proposal_sources": refs, "proposal_backend": "lexical"}
        for fields in (
            meta,
            dict(meta, proposal_reinforced=1),
            dict(meta, proposal_reinforced="false"),
            dict(meta, proposal_sources=[], proposal_reinforced=True),
            dict(meta, proposal_backend="none", proposal_reinforced=True),
        ):
            key = reader.learn("pilot", "episode", meta=fields)
            assert reader.read_episode(key)["proposal_reinforced"] is None


def test_filtered_proposal_does_not_report_nested_lookup_as_its_own(tmp_path):
    house = House(tmp_path)

    def reply(stage, prompt):
        return stage

    with (
        Agent(house.apartment("reader"), respond=reply) as reader,
        Agent(house.apartment("peer"), respond=reply) as peer,
    ):
        reader.learn("pilot")

        def reject(kind, text):
            assert reader.recall("pilot")
            return False

        result = run_council(
            "pilot", [reader, peer], arbitrate=reply, recall_policy=RecallPolicy(accept=reject)
        )
        row = reader.read_episode(result["episodes"]["reader"])
        assert row["proposal_sources"] == []
        assert row["proposal_backend"] == "none"
        assert row["proposal_reinforced"] is False
        assert reader.brain.db.execute("SELECT energy FROM nodes WHERE id=1").fetchone()[
            0
        ] == pytest.approx(1.1)


def test_custom_agent_can_report_full_records_then_reuse_its_buffer(tmp_path):
    class Custom(Agent):
        def propose(self, task, *, on_recall):
            hits = self.recall(task)
            hits[0]["extra"] = {"note": "fixture-only"}
            on_recall(hits)
            hits[0]["score"] = 0
            hits.clear()
            return "public"

    def respond(stage, prompt):
        return stage

    house = House(tmp_path)
    events = []
    with (
        Custom(house.apartment("east"), respond=respond) as east,
        Agent(house.apartment("west"), respond=respond) as west,
    ):
        source = east.learn("pilot fixture-only")
        result = run_council("pilot", [east, west], arbitrate=respond, observe=events.append)
        episode = result["episodes"]["east"]
        refs = events[1]["hits"]
        assert len(refs) == 1 and refs[0]["id"] == source and refs[0]["score"] > 0
        assert set(refs[0]) == {"id", "score"}
        assert "fixture-only" not in json.dumps(events)
        meta = east.brain.db.execute("SELECT meta FROM nodes WHERE id=?", (episode,)).fetchone()
        assert json.loads(meta[0]) == {"proposal_sources": refs}
        assert east.read_episode(episode)["proposal_backend"] is None
        assert east.read_episode(episode)["proposal_reinforced"] is None
        assert east.episode_sources(episode) == refs


@pytest.mark.parametrize(
    "hit",
    [
        {"id": "fixture-only", "score": 1},
        {"id": True, "score": 1},
        {"id": 1, "score": "fixture-only"},
        {"id": 1, "score": float("nan")},
        {"id": 1, "score": float("inf")},
        {"id": 1, "score": 2},
    ],
)
def test_invalid_custom_recall_is_rejected_before_emission(tmp_path, hit):
    class Custom(Agent):
        def propose(self, task, *, on_recall):
            on_recall([{"id": 1, "score": 1}, hit])
            pytest.fail("invalid recall was accepted")

    events = []
    house = House(tmp_path)
    with (
        Custom(house.apartment("east"), respond=lambda *_: "ok") as east,
        Agent(house.apartment("west"), respond=lambda *_: "ok") as west,
    ):
        east.learn("pilot")
        with pytest.raises(ValueError, match="^Invalid episode references$"):
            run_council("pilot", [east, west], arbitrate=lambda *_: "ok", observe=events.append)
        assert [event["stage"] for event in events] == ["task"]
        assert east.brain.stats()["nodes"] == 1


@pytest.mark.parametrize("stage", ["task", "propose", "critique", "revise", "synthesize"])
def test_reply_envelopes_stay_out_of_events_and_storage(tmp_path, stage):
    house = House(tmp_path)
    events = []
    envelope = {"detail": "fixture-only"}

    def respond(current, prompt):
        assert "fixture-only" not in prompt
        return envelope if current == stage else "public"

    with (
        Agent(house.apartment("east"), respond=respond) as east,
        Agent(house.apartment("west"), respond=respond) as west,
    ):
        task = envelope if stage == "task" else "pilot"
        with pytest.raises(TypeError, match=f"^Expected text for council {stage}$"):
            run_council(task, [east, west], arbitrate=respond, observe=events.append)
        assert all(e["stage"] != stage for e in events)
        assert "fixture-only" not in str(events)
        assert all(a.brain.stats()["nodes"] == 0 for a in (east, west))


def test_annotated_replies_only_share_plain_text(tmp_path):
    class Annotated(str):
        detail = "fixture-only"

        def __str__(self):
            return self.detail

    def respond(stage, prompt):
        assert "fixture-only" not in prompt
        return Annotated("public")

    house = House(tmp_path)
    events = []
    with (
        Agent(house.apartment("east"), respond=respond) as east,
        Agent(house.apartment("west"), respond=respond) as west,
    ):
        result = run_council(
            Annotated("pilot"), [east, west], arbitrate=respond, observe=events.append
        )
        assert type(result["synthesis"]) is str and result["synthesis"] == "public"
        assert all(type(e["text"]) is str for e in events if "text" in e)
        assert "fixture-only" not in east.read_episode(result["episodes"]["east"])["text"]


def test_custom_storage_cannot_publish_raw_receipts(tmp_path):
    receipts = {}

    class Custom(Agent):
        def learn(self, text, kind="fact"):
            return {"detail": "fixture-only"}

    events = []
    house = House(tmp_path)
    with (
        Custom(house.apartment("east"), respond=lambda *_: "ok") as east,
        Agent(house.apartment("west"), respond=lambda *_: "ok") as west,
    ):
        with pytest.raises(ValueError, match="^Expected a local episode ID from storage$"):
            run_council(
                "pilot",
                [east, west],
                arbitrate=lambda *_: "ok",
                observe=events.append,
                on_episode=receipts.__setitem__,
            )
        assert not receipts
        assert events[-1]["stage"] == "synthesize"
        assert "fixture-only" not in json.dumps(events)


def test_legacy_agent_overrides_keep_old_call_contract(tmp_path):
    class OldProposal(Agent):
        def propose(self, task):
            return "original"

    class OldStorage(Agent):
        def learn(self, text, kind="fact"):
            return super().learn(text, kind)

    def respond(stage, prompt):
        return stage

    house = House(tmp_path)
    events = []
    with (
        OldProposal(house.apartment("east"), respond=respond) as east,
        OldStorage(house.apartment("west"), respond=respond) as west,
    ):
        result = run_council("pilot", [east, west], arbitrate=respond, observe=events.append)
        assert result["proposals"]["east"] == "original"
        assert [e["agent"] for e in events if e["stage"] == "recall"] == ["west"]
        for agent in (east, west):
            assert agent.episode_sources(result["episodes"][agent.name]) is None


def test_unknown_episode_sources_are_distinct_from_empty_recall(tmp_path):
    with Agent(House(tmp_path).apartment("east")) as agent:
        fact = agent.learn("pilot")
        old = agent.learn("legacy episode", kind="episode")
        assert agent.episode_sources(old) is None
        for invalid in (fact, True, 0, 999, 2**63):
            with pytest.raises(ValueError):
                agent.episode_sources(invalid)
        malformed = agent.learn("custom", "episode", meta={"proposal_sources": ["unexpected"]})
        with pytest.raises(ValueError, match="Invalid episode references"):
            agent.episode_sources(malformed)


@pytest.mark.parametrize(
    "boundary,expected", [("synthesize", [0, 0]), ("second_write", [1, 0]), ("saved", [1, 1])]
)
def test_episode_commit_boundaries(tmp_path, boundary, expected):
    house = House(tmp_path)
    stages = []
    receipts = {}

    def observe(event):
        stages.append(event["stage"])
        if event["stage"] == boundary:
            raise InterruptedError

    def respond(stage, prompt):
        return stage

    with (
        Agent(house.apartment("east"), respond=respond) as east,
        Agent(house.apartment("west"), respond=respond) as west,
    ):
        if boundary == "second_write":
            west.brain.db.execute("""CREATE TRIGGER fail BEFORE INSERT ON nodes
                WHEN NEW.kind='episode' BEGIN SELECT RAISE(ABORT,'interrupted'); END""")
        error = sqlite3.IntegrityError if boundary == "second_write" else InterruptedError
        with pytest.raises(error):
            run_council(
                "pilot",
                [east, west],
                arbitrate=respond,
                observe=observe,
                on_episode=receipts.__setitem__,
            )

    assert stages[-1] == ("saved" if boundary == "saved" else "synthesize")
    assert receipts == dict.fromkeys(["east", "west"][: sum(expected)], 1)
    for name, count in zip(("east", "west"), expected, strict=True):
        with Agent(house.apartment(name)) as reopened:
            rows = reopened.brain.db.execute("SELECT text FROM nodes WHERE kind='episode'")
            assert [json.loads(row[0])["synthesis"] for row in rows] == ["synthesize"] * count


def test_episode_receipt_can_isolate_an_interrupted_round(tmp_path):
    house = House(tmp_path)
    receipts = {}
    stages = []

    def respond(stage, prompt):
        return "pilot"

    def interrupt(name, key):
        receipts[name] = key
        # A second connection must already see the commit.
        with Agent(house.apartment(name)) as reader:
            assert json.loads(reader.read_episode(key)["text"])["task"] == "pilot"
        raise InterruptedError

    with (
        Agent(house.apartment("east"), respond=respond) as east,
        Agent(house.apartment("west"), respond=respond) as west,
    ):
        previous = east.learn("pilot", "episode")
        with pytest.raises(TypeError, match="on_episode"):
            run_council(
                "pilot",
                [east, west],
                arbitrate=respond,
                on_episode=receipts,
                observe=stages.append,
            )
        assert not stages
        with pytest.raises(InterruptedError):
            run_council(
                "pilot",
                [east, west],
                arbitrate=respond,
                on_episode=interrupt,
                observe=stages.append,
            )
        assert stages[-1]["stage"] == "synthesize"
        assert receipts == {"east": 2}
        assert not west.recall("pilot")
        later = east.learn("pilot", "episode")

    with Agent(house.apartment("east"), distinct_episodes=False) as reopened:
        assert reopened.retire_episode(receipts["east"])
        assert reopened.read_episode(receipts["east"])["retired"]
        assert {hit["id"] for hit in reopened.recall("pilot")} == {previous, later}


def test_round_lookup_survives_process_exit_before_receipt(tmp_path):
    interrupted = uuid4()
    child = """
import os
import sys
from uuid import UUID
sys.path.insert(0, sys.argv[1])
from brainhouse import Agent, House, run_council

class ExitAfterCommit(Agent):
    def learn(self, *args, **kwargs):
        super().learn(*args, **kwargs)
        os._exit(23)

def reply(*args):
    return "pilot"

house = House(sys.argv[2])
with (
    ExitAfterCommit(house.apartment("east"), respond=reply) as east,
    Agent(house.apartment("west"), respond=reply) as west,
):
    run_council("pilot", [east, west], arbitrate=reply, round_id=UUID(sys.argv[3]),
                on_episode=lambda *_: os._exit(24))
"""
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            child,
            str(Path(__file__).resolve().parents[1]),
            str(tmp_path),
            interrupted.hex,
        ],
        timeout=15,
    )
    assert result.returncode == 23

    house = House(tmp_path)
    prompts, events, receipts = [], [], {}

    def reply(stage, prompt):
        prompts.append(prompt)
        return "pilot"

    with (
        Agent(house.apartment("east"), respond=reply, recall_kinds=("fact",)) as east,
        Agent(house.apartment("west"), respond=reply) as west,
    ):
        assert east.episode_for_round(interrupted) == 1
        assert west.episode_for_round(interrupted) is None
        # Reversing the order must still detect an existing receipt before inference.
        with pytest.raises(ValueError, match="already recorded"):
            run_council("pilot", [west, east], arbitrate=reply, round_id=interrupted)
        assert not prompts
        current = uuid4()
        result = run_council(
            "pilot",
            [east, west],
            arbitrate=reply,
            round_id=current,
            observe=events.append,
            on_episode=receipts.__setitem__,
        )
        assert result["episodes"] == receipts == {"east": 2, "west": 1}
        assert east.episode_for_round(current) == 2
        assert west.episode_for_round(current) == 1
        assert east.read_episode(1)["text"] == east.read_episode(2)["text"]
        public = json.dumps([prompts, events, result, east.read_episode(2)])
        for key in (interrupted, current):
            assert key.hex not in public and str(key) not in public
        assert east.retire_episode(1)
        assert [hit["id"] for hit in east.recall("pilot", reinforce=False)] == [2]
        assert east.episode_for_round(interrupted) == 1
        assert east.episode_for_round(current) == 2
        assert east.brain.db.execute("PRAGMA integrity_check").fetchone() == ("ok",)


def test_round_collision_rolls_back_episode_and_links(tmp_path):
    key = uuid4()
    home = House(tmp_path).apartment("east")
    with Agent(home) as writer, Agent(home) as other:
        assert other.episode_for_round(key) is None
        first = writer.learn("pilot", "episode", round_id=key)
        before = other.brain.stats()
        with pytest.raises(sqlite3.IntegrityError):
            other.learn("pilot", "episode", round_id=key)
        assert other.brain.stats() == before
        assert other.episode_for_round(key) == first
        assert not other.brain.db.in_transaction
        failed = uuid4()
        other.brain.db.execute("""CREATE TEMP TRIGGER refuse BEFORE INSERT ON council_rounds
                                   BEGIN SELECT RAISE(ABORT,'fixture'); END""")
        with pytest.raises(sqlite3.IntegrityError):
            other.learn("pilot", "episode", round_id=failed)
        assert other.episode_for_round(failed) is None
        assert other.brain.stats() == before
        with pytest.raises(ValueError, match="Only episodes"):
            other.learn("pilot", round_id=uuid4())
        other.brain.db.execute("PRAGMA query_only=ON")
        assert other.episode_for_round(key) == first


def test_round_requires_random_id_and_compatible_storage(tmp_path):
    class Legacy(Agent):
        def learn(self, text, kind="fact"):
            return super().learn(text, kind)

    house = House(tmp_path)

    def unexpected(*args):
        pytest.fail("validation must precede inference")

    with (
        Agent(house.apartment("east"), respond=unexpected) as east,
        Agent(house.apartment("west"), respond=unexpected) as west,
        Legacy(house.apartment("old"), respond=unexpected) as old,
    ):
        for invalid in ("pilot", True, UUID(int=0), uuid4().hex):
            with pytest.raises(ValueError, match="UUID4"):
                run_council("pilot", [east, west], arbitrate=unexpected, round_id=invalid)
        with pytest.raises(TypeError, match="round IDs"):
            run_council("pilot", [east, old], arbitrate=unexpected, round_id=uuid4())


def test_task_policy_is_local_even_when_response_fails(tmp_path):
    inputs = ["episode"]
    history = RecallPolicy(kinds=inputs, k=3)
    inputs.clear()
    assert history.kinds == ("episode",)
    with Agent(
        House(tmp_path).apartment("pilot"),
        respond=lambda _, p: p,
        recall_k=1,
        recall_min_facts=1,
    ) as agent:
        agent.learn("pilot", "episode")
        agent.learn("pilot review", "episode")
        agent.learn("pilot measurement")

        def inspect(policy=None):
            hits = []
            agent.propose("pilot", recall_policy=policy, reinforce=False, on_recall=hits.extend)
            return [h["id"] for h in hits]

        assert inspect() == [3]
        assert inspect(history) == [1]
        assert inspect(RecallPolicy(min_facts=0)) == [1]
        assert inspect(RecallPolicy(k=0)) == []
        assert inspect(RecallPolicy(kinds=[])) == []

        def fail(*args):
            raise InterruptedError

        agent.add_skill("check", fail)
        with pytest.raises(InterruptedError):
            inspect(history)
        agent.skills.clear()
        assert inspect() == [3]


def test_one_policy_respects_each_council_members_limits(tmp_path):
    house = House(tmp_path)

    def reply(*args):
        return "pilot"

    with (
        Agent(house.apartment("east"), respond=reply, recall_kinds=("fact",)) as east,
        Agent(house.apartment("west"), respond=reply, recall_k=1) as west,
    ):
        for agent in (east, west):
            agent.learn("pilot")
            agent.learn("pilot history", "episode")
            agent.learn("pilot vote", "episode")
        events = []
        result = run_council(
            "pilot",
            [east, west],
            arbitrate=reply,
            observe=events.append,
            recall_policy=RecallPolicy(kinds=("episode",), k=5),
        )
        reports = {e["agent"]: e["hits"] for e in events if e["stage"] == "recall"}
        assert reports["east"] == []
        assert [h["id"] for h in reports["west"]] == [2]
        for agent in (east, west):
            assert agent.episode_sources(result["episodes"][agent.name]) == reports[agent.name]
        assert east.brain.db.execute("SELECT energy FROM nodes WHERE id=1").fetchone() == (1,)
        assert west.brain.db.execute("SELECT energy FROM nodes WHERE id=2").fetchone() == (1.1,)
        events.clear()
        run_council("pilot", [east, west], arbitrate=reply, observe=events.append)
        assert [e["hits"][0]["id"] for e in events if e["stage"] == "recall"] == [1, 1]


def test_task_policy_validation_precedes_side_effects(tmp_path):
    class Legacy(Agent):
        def propose(self, task):
            pytest.fail("legacy proposal should never run")

    def unexpected(*args):
        pytest.fail("unexpected callback")

    for bad in ({"k": True}, {"min_facts": -1}, {"kinds": "fact"}):
        with pytest.raises(ValueError):
            RecallPolicy(**bad)
    house = House(tmp_path)
    with (
        Agent(house.apartment("east"), respond=unexpected, recall_query=unexpected) as agent,
        Legacy(house.apartment("west"), respond=unexpected) as old,
    ):
        with pytest.raises(TypeError, match="RecallPolicy"):
            agent.propose("pilot", recall_policy={})
        with pytest.raises(TypeError, match="recall_policy"):
            run_council(
                "pilot",
                [agent, old],
                arbitrate=unexpected,
                observe=unexpected,
                recall_policy=RecallPolicy(kinds=("fact",)),
            )


def test_direction_filter_before_reinforcement_and_episode_sources(tmp_path):
    task = "Which shipment leaves orchard for pier?"
    home = House(tmp_path).apartment("dispatch")
    reverse = "Cargo from pier to orchard departs at dawn."
    forward = "Cargo from orchard to pier departs at noon."

    def reply(stage, prompt):
        assert reverse not in prompt
        if stage == "propose":
            assert forward in prompt
        return "noon"

    with Agent(home, lexical_mode="words", recall_k=1, respond=reply) as agent:
        agent.learn(reverse)
        agent.learn(forward)
        assert agent.recall(task, k=1, reinforce=False)[0]["id"] == 1
        policy = RecallPolicy(
            accept=lambda kind, text: text.startswith("Cargo from orchard to pier ")
        )
        for _ in range(2):
            agent.propose(task, recall_policy=policy)
        with Agent(House(tmp_path).apartment("porter"), respond=reply) as peer:
            peer.learn(forward)
            peer.learn(reverse)
            result = run_council(task, [agent, peer], arbitrate=reply, recall_policy=policy)
            peer_sources = peer.episode_sources(result["episodes"][peer.name])
            assert [h["id"] for h in peer_sources] == [1]
        sources = agent.episode_sources(result["episodes"][agent.name])
        assert [h["id"] for h in sources] == [2]
        energies = dict(agent.brain.db.execute("SELECT id, energy FROM nodes"))
        assert energies[1] == 1
        assert energies[2] == pytest.approx(1.3)


def test_invalid_record_filter_cannot_partially_reinforce(tmp_path):
    with pytest.raises(TypeError, match="accept"):
        RecallPolicy(accept=True)
    with Agent(House(tmp_path).apartment("dispatch")) as agent:
        agent.learn("cargo west")
        agent.learn("cargo east")
        before = agent.brain.db.total_changes
        with pytest.raises(TypeError, match="boolean"):
            agent.propose(
                "cargo",
                recall_policy=RecallPolicy(
                    accept=lambda kind, text: True if text.endswith("west") else 1
                ),
            )
        assert agent.brain.db.total_changes == before
