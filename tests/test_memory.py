from contextlib import ExitStack
import json
import sqlite3
import pytest
from brainhouse import Agent, House, IsolationError, run_council
from brainhouse.__main__ import demo


@pytest.fixture
def house(tmp_path):
    return House(tmp_path)


def test_sparse_scan_preserves_signed_cosine_and_legacy_dimensions():
    from brainhouse.brain import DIM, _compare_hashes, cos, embed

    vectors = [
        embed("..."),
        embed("pilot pilot 12"),
        embed("Launch plan 试点"),
        embed(" ".join(f"term{i}" for i in range(300))),
        [(-1.0 if i % 2 else 1.0) / 16 for i in range(DIM)],
    ]
    for vector in vectors:
        compare = _compare_hashes(vector)
        for other in vectors:
            for candidate in (other, other[:31], other + [0.125]):
                assert compare(candidate) == cos(vector, candidate)


@pytest.mark.parametrize("mode", ["hashed", "words"])
@pytest.mark.parametrize("fallback", [False, True])
def test_equivalent_unicode_spelling_in_recall(house, mode, fallback):
    from unicodedata import normalize

    def unavailable(_):
        raise ValueError

    with Agent(
        house.apartment("reader"),
        lexical_mode=mode,
        lexical_floor=0.99,
        encoder=unavailable if fallback else None,
    ) as agent:
        for word in (
            "caf\u00e9",
            "ma\u00f1ana",
            "über",
            "año",
            "r\u00e9sum\u00e9",
            "\u00e9t\u00e9",
        ):
            expanded = normalize("NFD", word)
            assert expanded != word
            key = agent.learn(word)
            assert agent.recall(expanded, reinforce=False)[0]["id"] == key
            second = agent.learn(expanded)
            for query in (word, expanded):
                hits = agent.recall(query, reinforce=False)
                assert [(r["id"], r["text"], r["score"]) for r in hits] == [
                    (key, word, 1.0),
                    (second, expanded, 1.0),
                ]
        assert not agent.recall("cafe", reinforce=False)


@pytest.mark.parametrize("mode", ["hashed", "words"])
@pytest.mark.parametrize("fallback", [False, True])
def test_proposal_keeps_original_unicode_evidence(house, mode, fallback):
    calls = []
    source = "u\u0308ber"
    query = "über"

    def encode(texts):
        calls.append(texts.copy())
        if fallback:
            raise ValueError
        return [[1, 0] for _ in texts]

    with Agent(
        house.apartment("reader"),
        lexical_mode=mode,
        encoder=encode,
        respond=lambda stage, prompt: prompt,
    ) as reader:
        key = reader.learn(source)
        refs = []
        prompt = reader.propose(query, on_recall=refs.extend, reinforce=False)
        assert calls == [[query, source]]
        assert prompt.splitlines() == ["", query, "Make an independent proposal.", source]
        assert [r["id"] for r in refs] == [key]
        expected = "words-fallback" if mode == "words" else "lexical-fallback"
        assert reader.brain.last_retrieval == (expected if fallback else "semantic")


@pytest.mark.parametrize("mode", ["hashed", "words"])
def test_lexical_marks_and_script_boundaries(house, mode):
    with Agent(house.apartment("reader"), lexical_mode=mode) as reader:
        for left, right in (
            ("दाल", "दिल"),
            ("q", "q\u0301"),
            ("coco", "ϲοϲο"),
        ):
            key = reader.learn(left)
            assert key not in {h["id"] for h in reader.recall(right, reinforce=False)}
        for left, right in (("が", "か\u3099"), ("가", "\u1100\u1161")):
            key = reader.learn(left)
            assert reader.recall(right, reinforce=False)[0]["id"] == key


@pytest.mark.parametrize("fallback", [False, True])
def test_numeric_lookup_ignores_bucket_collisions_and_recovers_cancelled_hits(house, fallback):
    def unavailable(_):
        raise ValueError

    with Agent(house.apartment("reader"), encoder=unavailable if fallback else None) as reader:
        wrong = reader.learn("Dispatch bay 14 handles freight")
        right = reader.learn("Dispatch bay 91 handles freight")
        assert reader.recall("46") == []
        assert reader.recall(" 91 ") == [
            {
                "id": right,
                "kind": "fact",
                "text": "Dispatch bay 91 handles freight",
                "score": 0.333,
            }
        ]
        assert reader.brain.db.execute(
            "SELECT energy FROM nodes WHERE id=?", (wrong,)
        ).fetchone() == (1.0,)
        assert reader.brain.last_retrieval == ("lexical-fallback" if fallback else "lexical")


def test_numeric_lookup_keeps_literal_codes_and_repeated_features(house):
    with Agent(house.apartment("reader")) as reader:
        for text in ("bay 014", "bay 140", "bay14", "bay １４"):
            reader.learn(text)
        record = reader.learn("bay 14 bay 14")
        # Two doubled words, one doubled pair and one unrepeated pair.
        assert reader.recall("14", reinforce=False) == [
            {"id": record, "kind": "fact", "text": "bay 14 bay 14", "score": 0.555}
        ]


@pytest.mark.parametrize("reverse", [False, True])
def test_standalone_code_links_require_the_same_token_in_either_order(house, reverse):
    with Agent(house.apartment("reader")) as reader:
        records = ["bay 14", "46", "14"]
        for text in records[::-1] if reverse else records:
            reader.learn(text)
        edges = reader.brain.db.execute("SELECT src,dst,confidence FROM edges").fetchall()
        assert edges == [(3, 1, 0.577)]


def test_numeric_lookup_sweep(house):
    with Agent(house.apartment("reader")) as agent:
        for code in range(32):
            agent.learn(f"Dispatch bay {code} handles freight")
        for code in range(1000):
            hits = agent.recall(str(code), reinforce=False)
            assert [hit["id"] for hit in hits] == ([code + 1] if code < 32 else [])


def test_numeric_lookup_respects_similarity_floor_and_semantic_priority(house):
    home = house.apartment("reader")
    with Agent(home, lexical_floor=0.6) as agent:
        agent.learn("bay 14")
        assert agent.recall("14") == []
    with Agent(home, encoder=lambda batch: [[1]] * len(batch)) as agent:
        assert agent.recall("46")[0]["text"] == "bay 14"
        assert agent.brain.last_retrieval == "semantic"


def test_single_word_false_match_neither_links_nor_reinforces(house):
    from brainhouse.brain import embed

    with Agent(house.apartment("reader")) as reader:
        assert embed("coco") == embed("が")
        older = reader.learn("coco")
        assert reader.recall("が") == []
        current = reader.learn("か\u3099")
        assert [h["id"] for h in reader.recall("が")] == [current]
        assert reader.brain.db.execute("SELECT COUNT(*) FROM edges").fetchone() == (0,)
        assert reader.brain.db.execute(
            "SELECT energy FROM nodes WHERE id=?", (older,)
        ).fetchone() == (1.0,)
        assert reader.recall("COCO")[0]["id"] == older


@pytest.mark.parametrize(
    "original,query,old_tokens",
    [("cafe\u0301", "caf\u00e9", "cafe"), ("दाल", "दाल", "द ल")],
)
def test_decomposed_legacy_vector_is_read_without_rewriting(house, original, query, old_tokens):
    from brainhouse.brain import embed

    home = house.apartment("reader")
    with Agent(home) as writer:
        key = writer.learn(original)
        # Earlier tokenization treated combining marks as separators.
        stored = json.dumps(embed(old_tokens))
        with writer.brain.db as db:
            db.execute("UPDATE nodes SET vec=? WHERE id=?", (stored, key))
    with Agent(home) as reader:
        assert reader.recall(query, reinforce=False)[0]["text"] == original
        current = reader.learn(query)
        assert reader.brain.db.execute(
            "SELECT confidence FROM edges WHERE src=? AND dst=?", (current, key)
        ).fetchone() == (1.0,)
        assert reader.brain.db.execute(
            "SELECT text,vec,energy FROM nodes WHERE id=?", (key,)
        ).fetchone() == (original, stored, 1.0)


def test_sparse_and_full_scores_keep_small_terms_after_cancellation():
    from brainhouse.brain import cos, _compare_hashes

    query = [0.5, 0.0, 0.5, 0.5]
    candidate = [0.5, 0.0, 2.0**-56, -0.5]
    assert cos(query, candidate) == _compare_hashes(query)(candidate) == 2.0**-57


def test_graph_and_retrieval_match_full_dot_products(house, monkeypatch):
    import brainhouse.brain as storage

    def run(name):
        with Agent(house.apartment(name)) as agent:
            for i in range(16):
                agent.learn(f"Pilot group {i % 4} invites {i} users")
            agent.correct_fact(3, "Pilot group 2 invites 99 users")
            agent.learn("Pilot group 2 invites 99 users")
            agent.learn("No related measurements")
            edges = agent.brain.db.execute(
                "SELECT src,dst,confidence,shadow FROM edges ORDER BY src,dst"
            ).fetchall()
            rankings = [
                agent.recall(query, k=8)
                for query in ("Pilot", "group 2", "99 users", "Pilot", "...", "No measurements")
            ]
            return edges, rankings

    actual = run("sparse")
    monkeypatch.setattr(storage, "_compare_hashes", lambda a: lambda b: storage.cos(a, b))
    assert actual == run("reference")
    assert {edge[3] for edge in actual[0]} == {0, 1}


@pytest.mark.parametrize(
    "name", ["", "a", "../bob", "a/b", "..", "two words", "aux", "com1", "a" * 42]
)
def test_reject_invalid_names(house, name):
    with pytest.raises(IsolationError):
        house.apartment(name)


def test_diagnostics_omit_supplied_names_and_paths(house):
    marker = "synthetic-marker"
    for value in [marker + " extra", [marker], marker.encode()]:
        with pytest.raises(IsolationError) as problem:
            house.apartment(value)
        assert marker not in str(problem.value)
    apartment = house.apartment(marker)
    with pytest.raises(IsolationError) as problem:
        apartment._path("../other/fixture.txt")
    assert marker not in str(problem.value) and "fixture.txt" not in str(problem.value)
    with Agent(apartment) as agent, pytest.raises(ValueError) as missing:
        agent.ask("propose", "task")
    assert marker not in str(missing.value)


def test_paths(house):
    apt = house.apartment("alice")
    assert apt.skills_dir().is_dir()
    with pytest.raises(IsolationError):
        apt._path("../bob/brain.db")


@pytest.mark.parametrize("semantic", [False, True])
def test_repeated_episode_text_uses_one_slot_without_merging_sources(house, semantic):
    home = house.apartment("planner")
    encoder = (lambda batch: [[1]] * len(batch)) if semantic else None
    with Agent(home, encoder=encoder) as agent:
        fact = agent.learn("pilot")
        older = agent.learn("pilot", "episode", meta={"proposal_sources": []})
        refs = [{"id": fact, "score": 1.0}]
        newer = agent.learn("pilot", "episode", meta={"proposal_sources": refs})
        other = agent.learn("pilot")
        assert [h["id"] for h in agent.recall("pilot", 3, reinforce=False)] == [
            fact,
            older,
            other,
        ]
        db = agent.brain.db
        with db:
            db.execute("UPDATE nodes SET energy=1.5 WHERE id=?", (newer,))
        assert [h["id"] for h in agent.recall("pilot", 3)] == [newer, fact, other]
        assert db.execute("SELECT energy FROM nodes WHERE id=?", (older,)).fetchone() == (1,)
        assert agent.episode_sources(newer) == refs
        assert agent.episode_sources(older) == []
    with Agent(home, distinct_episodes=False) as agent:
        assert {h["id"] for h in agent.recall("pilot", kinds=("episode",))} == {older, newer}
    with Agent(home) as agent:
        agent.correct_fact(fact, "updated pilot")
        assert [h["id"] for h in agent.recall("pilot", kinds=("episode",))] == [older]


def test_reopen(house):
    with Agent(house.apartment("alice")) as alice, Agent(house.apartment("bob")) as bob:
        alice.learn("Kestrel launches on Tuesday.")
        bob.learn("Merlin launches on Friday.")
        assert alice.home.brain_db != bob.home.brain_db
    assert house.tenants() == ["alice", "bob"]
    with Agent(house.apartment("alice")) as alice, Agent(house.apartment("bob")) as bob:
        assert alice.recall("Kestrel")[0]["text"] == "Kestrel launches on Tuesday."
        assert bob.recall("Merlin")[0]["text"] == "Merlin launches on Friday."
        assert not alice.recall("Merlin")
        assert not bob.recall("Kestrel")
    with pytest.raises(sqlite3.ProgrammingError):
        alice.recall("Kestrel")


def test_links_and_recall(house):
    with Agent(house.apartment("alice")) as a:
        a.learn("blue sky")
        a.learn("blue sky", "note")
        assert a.brain.stats()["edges"] == 1
        assert not a.recall("blue", 0)
        assert not a.brain.recall("blue", kinds=())
        assert len(a.brain.recall("blue", kinds=("note",))) == 1
        assert a.recall("blue", 1)[0]["kind"] == "note"
        a.brain.decay(0.5)
        assert a.recall("blue sky", 1)[0]["score"] < 1


def test_inspection_does_not_train_the_next_query(house):
    home = house.apartment("team")
    with Agent(home) as agent:
        monday = agent.learn("Pilot opens Monday")
        friday = agent.learn("Pilot opens Friday")
        db = agent.brain.db
        writes = db.total_changes
        db.execute("PRAGMA query_only=ON")
        with pytest.raises(TypeError):
            agent.recall("Friday", reinforce="false")
        assert agent.recall("Friday", 1, reinforce=False)[0]["id"] == friday
        preview = agent.recall("Pilot opens", reinforce=False)
        assert [h["id"] for h in preview] == [monday, friday]
        assert db.total_changes == writes
    with Agent(home) as agent:
        assert agent.recall("Pilot opens", reinforce=False) == preview
        agent.recall("Friday", 1)
        assert agent.recall("Pilot opens", 1, reinforce=False)[0]["id"] == friday


def test_inspection_does_not_commit_a_callers_transaction(house):
    home = house.apartment("team")
    with Agent(home) as agent, Agent(home) as other:
        key = agent.learn("Pilot opens Friday")
        db = agent.brain.db
        db.execute("UPDATE nodes SET energy=2 WHERE id=?", (key,))
        assert not agent.recall("")
        assert not agent.recall("unrelated", kinds=("episode",))
        assert agent.recall("Pilot opens Friday", reinforce=False)[0]["score"] == 1.5
        assert db.in_transaction
        assert other.recall("Pilot opens Friday", reinforce=False)[0]["score"] == 1
        db.rollback()


@pytest.mark.parametrize(
    ("operation", "args"),
    [
        ("add", ("second pilot",)),
        ("log_event", ("skill", "pilot", "invite", "ok")),
        ("consolidate", ()),
        ("sleep", ()),
        ("decay", ()),
        ("recall", ("pilot",)),
        ("correct_fact", (1, "pilot closed")),
        ("retire_episode", (2,)),
    ],
)
def test_memory_writes_leave_caller_in_control(house, operation, args):
    home = house.apartment("team")
    with Agent(home) as agent, Agent(home) as observer:
        key = agent.learn("pilot")
        agent.learn("vote", "episode")
        db = agent.brain.db
        db.execute("UPDATE nodes SET energy=2 WHERE id=?", (key,))
        changes = db.total_changes
        with pytest.raises(sqlite3.OperationalError):
            getattr(agent.brain, operation)(*args)
        assert db.in_transaction and db.total_changes == changes
        assert agent.recall("pilot", reinforce=False)[0]["score"] == 1.5
        assert observer.recall("pilot", reinforce=False)[0]["score"] == 1
        db.commit()
        assert observer.recall("pilot", reinforce=False)[0]["score"] == 1.5


def test_shadow_link(house):
    with Agent(house.apartment("alice")) as a:
        a.learn("blue sky")
        a.learn("blue")
        assert a.brain.stats()["shadow_edges"] == 1
        a.brain.decay()
        assert a.brain.stats()["edges"] == 1


@pytest.mark.parametrize("operation", ["decay", "sleep"])
def test_failed_decay_releases_writer_and_rolls_back(house, operation):
    home = house.apartment("planner")
    with Agent(home) as first, Agent(home) as second:
        first.learn("blue sky")
        first.learn("blue")
        first.brain.log_event("skill", "release", "schedule", "ok")
        db = first.brain.db
        other = second.brain.db
        other.execute("PRAGMA busy_timeout=0")
        db.execute("""CREATE TEMP TRIGGER stop_decay AFTER UPDATE OF shadow ON edges
                      BEGIN SELECT RAISE(ABORT, 'interrupted'); END""")
        with pytest.raises(sqlite3.IntegrityError, match="interrupted"):
            getattr(first.brain, operation)(0.5)
        assert not db.in_transaction
        for connection in (db, other):
            assert connection.execute("SELECT energy FROM nodes").fetchall() == [(1.0,), (1.0,)]
            assert connection.execute("SELECT shadow FROM edges").fetchall() == [(1,)]
            assert connection.execute("SELECT consolidated FROM events").fetchall() == [(0,)]
        report = second.brain.sleep(0.5)
        assert report["new_patterns"] == 1
        assert db.execute("SELECT energy FROM nodes").fetchall() == [(0.5,)] * 3
        assert first.brain.consolidate() == 0


def test_patterns(house):
    with Agent(house.apartment("alice")) as a:
        for outcome in ("ok", "ok", "fail", None):
            a.brain.log_event("skill", "release", "schedule", outcome)
        with pytest.raises(ValueError):
            a.brain.sleep(-1)
        assert a.brain.sleep()["new_patterns"] == 2
        assert a.brain.consolidate() == 0
        metadata = [json.loads(m) for (m,) in a.brain.db.execute("select meta from nodes")]
        assert {m["outcome"]: m["evidence_n"] for m in metadata} == {"ok": 2, "fail": 1}


def test_batch_reuses_patterns_with_exact_keys_and_ordered_weights(house):
    with Agent(house.apartment("planner")) as agent:
        brain = agent.brain
        labels = ("check|ok\0north", "check", "check\0south", "check\twest", "測試")
        for label in labels:
            brain.log_event("skill", "first", label, "ok")
        assert brain.consolidate() == len(labels)
        for i, label in enumerate(labels):
            for _ in range(i + 1):
                brain.log_event("skill", "later", label, "ok")
        # The batch contains more distinct keys than the query can bind individually.
        brain.db.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 3)
        queries = []
        brain.db.set_trace_callback(queries.append)
        try:
            assert brain.consolidate() == 0
            assert brain.consolidate() == 0
        finally:
            brain.db.set_trace_callback(None)
        assert sum("FROM nodes" in query for query in queries) == 1
        rows = brain.db.execute("SELECT text, meta, energy FROM nodes ORDER BY id").fetchall()
        assert len(rows) == len(labels)
        expected = 1.0
        for i, (text, meta, energy) in enumerate(rows):
            expected += 0.2
            assert energy == expected
            assert text == f"Success: {labels[i]} — first"
            assert json.loads(meta)["evidence_n"] == i + 2


def test_long_actions_keep_separate_evidence_after_reopen(house):
    home = house.apartment("planner")
    prefix = "check " * 20
    with Agent(home) as agent:
        for label in ("", "north", "south"):
            agent.brain.log_event("skill", "route", prefix + label, "ok")
        assert agent.brain.consolidate() == 3

    with Agent(home) as agent:
        agent.brain.log_event("skill", "route", prefix + "north", "ok")
        assert agent.brain.consolidate() == 0
        db = agent.brain.db
        actions = [row[0] for row in db.execute("SELECT action FROM events ORDER BY id")]
        assert actions[0] == prefix
        assert actions[1] == actions[3] != actions[2]
        for action in actions:
            assert "north" not in action and "south" not in action
        rows = db.execute("SELECT text, meta FROM nodes ORDER BY id").fetchall()
        assert [json.loads(meta)["evidence_n"] for _, meta in rows] == [1, 2, 1]
        assert len({text for text, _ in rows}) == 3


def test_council(house):
    calls = []

    def responder(name):
        def answer(stage, prompt):
            calls.append((name, stage, prompt))
            return f"{name}-{stage}"

        return answer

    with ExitStack() as stack:
        agents = [
            stack.enter_context(Agent(house.apartment(name), respond=responder(name)))
            for name in ["alice", "bob", "eve"]
        ]
        agents[0].add_skill("forecast", lambda task: "sunny")
        agents[0].learn("Launch planning")
        result = run_council("Launch", agents, arbitrate=responder("judge"))
        assert [stage for name, stage, prompt in calls] == ["propose"] * 3 + [
            "critique"
        ] * 6 + ["revise"] * 3 + ["synthesize"]
        assert "sunny" in calls[0][2] and "Launch planning" in calls[0][2]
        assert all("sunny" not in p and "Launch planning" not in p for _, _, p in calls[1:])
        assert all("-propose" not in p for _, _, p in calls[:3])
        assert result["synthesis"] == "judge-synthesize"
        for a in agents:
            assert len(result["critiques"][a.name]) == 2
            episodes = a.brain.db.execute(
                "select text from nodes where kind='episode'"
            ).fetchall()
            assert len(episodes) == 1
            episode = json.loads(episodes[0][0])
            assert episode["my_final"] == a.name + "-revise"
            assert episode["critiques_received"] == result["critiques"][a.name]
            assert all(a.name + "-critique" not in c for c in episode["critiques_received"])


def test_invalid_council(house):
    with Agent(house.apartment("alice")) as a, Agent(house.apartment("bob")) as b:
        for members in [[], [a], [a, a], [a, b]]:
            with pytest.raises(ValueError):
                run_council("task", members, arbitrate=lambda *_: "unused")


def test_failed_arbitration(house):
    def fail(*args):
        raise RuntimeError("cancelled")

    with (
        Agent(house.apartment("alice"), respond=lambda *_: "ok") as a,
        Agent(house.apartment("bob"), respond=lambda *_: "ok") as b,
    ):
        with pytest.raises(RuntimeError, match="cancelled"):
            run_council("task", [a, b], arbitrate=fail)
        assert a.brain.stats()["nodes"] == b.brain.stats()["nodes"] == 0


def test_cli(capsys):
    demo()
    result = capsys.readouterr().out
    assert "Kestrel    hit     -" in result
    assert "Merlin     -       hit" in result
    assert "scripted" in result


@pytest.mark.parametrize("support,servers", [(12, 25), (40, 25), (0, 10), (10, 10)])
def test_pilot(support, servers):
    from brainhouse.pilot import pilot

    result = pilot(support, servers)
    assert result["proposals"] == {"support": f"cap={support}", "servers": f"cap={servers}"}
    assert set(result["finals"].values()) == {f"cap={min(support, servers)}"}
    assert result["synthesis"] == f"Invite {min(support, servers)} users."


def test_episode_round_limits_before_ranking_and_respects_withdrawal(house):
    from uuid import uuid4
    from brainhouse import RecallPolicy, EvidenceUnavailable

    key, other, pending = uuid4(), uuid4(), uuid4()
    with Agent(house.apartment("support")) as agent:
        fact = agent.learn("Pilot capacity: 12")
        chosen = agent.learn("Pilot approval", "episode", round_id=key)
        agent.learn("Pilot approval", "episode", round_id=other)
        agent.learn("Pilot capacity", "episode")
        seen = []

        def accept(kind, text):
            seen.append(text)
            return True

        hits = agent.recall(
            "Pilot capacity", episode_round=key, accept=accept, prefer_latest_copy=True
        )
        assert {hit["id"] for hit in hits} == {fact, chosen}
        assert seen == ["Pilot capacity: 12", "Pilot approval"]
        assert [
            row[0]
            for row in agent.brain.db.execute(
                "SELECT id FROM nodes WHERE energy > 1 ORDER BY id"
            )
        ] == [fact, chosen]
        assert [h["id"] for h in agent.recall("Pilot capacity", episode_round=pending)] == [
            fact
        ]
        assert agent.recall("Pilot", kinds=("episode",), episode_round=pending) == []
        with pytest.raises(EvidenceUnavailable):
            agent.recall(
                "Pilot", kinds=("episode",), episode_round=pending, require_unique=True
            )
        with pytest.raises(ValueError):
            agent.recall("Pilot", episode_round=key.hex)
        with pytest.raises(ValueError):
            RecallPolicy(episode_round=key.hex)
        agent.retire_episode(chosen)
        assert agent.recall("Pilot", kinds=("episode",), episode_round=key) == []


def test_round_filter_rechecks_receipt_after_callback(house):
    from uuid import uuid4

    key = uuid4()
    home = house.apartment("support")
    with Agent(home) as reader, Agent(home) as writer:
        nid = reader.learn("Pilot approval", "episode", round_id=key)

        def detach(kind, text):
            with writer.brain.db:
                writer.brain.db.execute("DELETE FROM council_rounds WHERE episode_id=?", (nid,))
            return True

        assert reader.recall("Pilot", episode_round=key, accept=detach) == []
        assert reader.brain.db.execute(
            "SELECT energy FROM nodes WHERE id=?", (nid,)
        ).fetchone() == (1.0,)
