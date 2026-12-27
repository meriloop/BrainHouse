"""Corrections retain provenance without returning retired facts to the council."""

import sqlite3

import pytest

from brainhouse import Agent, House
from brainhouse.retrieval_probe import FACTS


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


def test_revision_during_semantic_encoding(tmp_path):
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
            assert reader.recall("schedule", 1)[0]["id"] == other
            assert set(reader.brain._index._vectors) == {other}
            hits = reader.recall("schedule")
            assert {hit["text"] for hit in hits} == {"independent schedule", "new schedule"}
            assert batches[-1] == ["schedule", "new schedule"]
            assert reader.brain.db.execute(
                "SELECT energy FROM nodes WHERE id=?", (old,)
            ).fetchone() == (1.0,)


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
