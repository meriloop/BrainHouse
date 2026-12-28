"""Synthetic vectors test retrieval mechanics without downloading or loading a model."""

import json
import sys
from unittest.mock import Mock

import pytest

from brainhouse import Agent, House, LocalEncoder, RecallPolicy
from brainhouse.semantic import SemanticIndex


@pytest.mark.parametrize(
    "mode, backend", [("hashed", "lexical"), ("words", "words"), ("han_bigrams", "han_bigrams")]
)
def test_fallback_guard_only_freezes_failed_batches(tmp_path, mode, backend):
    home = House(tmp_path).apartment("reader")
    encode = Mock(side_effect=[RuntimeError(), [], [[1], [1]], [[1]], RuntimeError()])
    with Agent(home, encoder=encode, lexical_mode=mode) as agent:
        agent.learn("museum")
        db = agent.brain.db
        before = db.total_changes
        db.execute("PRAGMA query_only=ON")
        for _ in range(2):
            assert agent.recall("museum", reinforce_fallback=False)[0]["score"] == 1
            assert agent.brain.last_retrieval == backend + "-fallback"
        assert db.total_changes == before
        db.execute("PRAGMA query_only=OFF")
        assert agent.recall("museum", reinforce_fallback=False)[0]["score"] == 1
        assert agent.brain.last_retrieval == "semantic"
        assert (
            agent.recall("museum", reinforce=False, reinforce_fallback=False)[0]["score"]
            == 1.05
        )
        assert agent.recall("museum")[0]["score"] == 1.05
        assert agent.brain.last_retrieval == backend + "-fallback"
        assert encode.call_count == 5

    with Agent(home, lexical_mode=mode) as agent:
        assert agent.recall("museum", reinforce_fallback=False)[0]["score"] == 1.1
        assert agent.brain.last_retrieval == backend
        assert agent.recall("museum", reinforce=False)[0]["score"] == 1.15
        with pytest.raises(TypeError, match="reinforce_fallback"):
            agent.recall("museum", reinforce_fallback=0)
        with pytest.raises(TypeError, match="reinforce_fallback"):
            RecallPolicy(reinforce_fallback=1)


def test_existing_store_and_cache(tmp_path):
    home = House(tmp_path).apartment("planner")
    with Agent(home) as agent:
        flight = agent.learn("flight departure")
        agent.learn("apples")
        agent.learn("ignored", kind="note")
        original = agent.brain.db.execute("SELECT id, vec FROM nodes ORDER BY id").fetchall()

    calls = []

    def encode(batch):
        calls.append(batch)
        return [[2, 0] if text in {"takeoff", "flight departure"} else [0, 3] for text in batch]

    with Agent(home, encoder=encode) as agent:
        hits = agent.brain.recall("takeoff", kinds=("fact",))
        assert agent.brain.last_retrieval == "semantic"
        assert [(hit["id"], hit["score"]) for hit in hits] == [(flight, 1.0)]
        assert calls == [["takeoff", "flight departure", "apples"]]
        assert agent.brain.recall("takeoff", kinds=("fact",))[0]["score"] == 1.05
        assert calls[-1] == ["takeoff"]
        agent.recall("takeoff")
        assert calls[-1] == ["takeoff", "ignored"]
        assert (
            original
            == agent.brain.db.execute("SELECT id, vec FROM nodes ORDER BY id").fetchall()
        )
    with Agent(home) as reopened:
        assert reopened.recall("apples")[0]["text"] == "apples"
        assert reopened.brain.last_retrieval == "lexical"


@pytest.mark.parametrize("fallback", [False, True])
def test_proposal_kinds_apply_before_encoding_and_ranking(tmp_path, fallback):
    calls = []

    def encode(batch):
        calls.append(batch)
        if fallback:
            raise ValueError
        return [[1]] * len(batch)

    kinds = ["fact"]
    with Agent(
        House(tmp_path).apartment("planner"),
        encoder=encode,
        recall_kinds=kinds,
        recall_k=1,
        respond=lambda stage, prompt: prompt,
    ) as agent:
        kinds.append("episode")
        agent.learn("pilot", "episode")
        agent.learn("pilot note", "note")
        old = agent.learn("pilot Monday")
        current = agent.correct_fact(old, "pilot Thursday")
        sources = []
        assert "Thursday" in agent.propose("pilot", on_recall=sources.extend)
        assert calls == [["pilot", "pilot Thursday"]]
        assert [hit["id"] for hit in sources] == [current]
        assert agent.brain.last_retrieval == ("lexical-fallback" if fallback else "semantic")
        assert agent.recall("pilot", kinds=[], reinforce=False) == []
        assert len(calls) == 1


def test_empty_proposal_selection_does_not_recall_everything(tmp_path):
    home = House(tmp_path).apartment("planner")
    with Agent(home, recall_kinds=[], respond=lambda stage, prompt: prompt) as agent:
        fact = agent.learn("pilot schedule")
        assert "schedule" not in agent.propose("pilot")
        assert agent.recall("pilot", kinds=("fact",), reinforce=False)[0]["id"] == fact
        assert agent.brain.db.execute("SELECT energy FROM nodes").fetchone() == (1,)
    for invalid in ("fact", [None], [""]):
        with pytest.raises(ValueError):
            Agent(home, recall_kinds=invalid)


def test_reserve_only_eligible_facts_without_reinforcing_skipped_records(tmp_path):
    def encode(batch):
        return [[0, 1] if text == "irrelevant" else [1, 0] for text in batch]

    with Agent(
        House(tmp_path).apartment("planner"),
        encoder=encode,
        recall_min_facts=1,
        recall_k=2,
        respond=lambda stage, prompt: prompt,
    ) as agent:
        first = agent.learn("decision", "episode")
        other = agent.learn("other", "note")
        agent.learn("irrelevant")
        fact = agent.learn("measurement")
        assert [h["id"] for h in agent.recall("query", 2, reinforce=False)] == [first, other]
        refs = []
        prompt = agent.propose("query", on_recall=refs.extend)
        assert [h["id"] for h in refs] == [first, fact]
        assert "measurement" in prompt and "other" not in prompt
        assert agent.brain.db.execute("SELECT energy FROM nodes ORDER BY id").fetchall() == [
            (1.1,),
            (1,),
            (1,),
            (1.1,),
        ]
        assert [h["id"] for h in agent.recall("query", 3, min_facts=5, reinforce=False)] == [
            first,
            fact,
            other,
        ]
        assert [h["id"] for h in agent.recall("query", 1, min_facts=2, reinforce=False)] == [
            fact
        ]
        assert [h["id"] for h in agent.recall("query", 1, kinds=("note",), min_facts=1)] == [
            other
        ]


@pytest.mark.parametrize("reinforce", [True, False])
def test_concurrent_replacement_releases_reserved_slot(tmp_path, reinforce):
    home = House(tmp_path).apartment("planner")
    with Agent(home) as writer:
        note = writer.learn("note", "note")
        old = writer.learn("old")

        def encode(batch):
            writer.correct_fact(old, "revised")
            return [[1]] * len(batch)

        with Agent(home, encoder=encode) as reader:
            hits = reader.recall("query", 1, min_facts=1, reinforce=reinforce)
            assert [h["id"] for h in hits] == [note]


@pytest.mark.parametrize("value", [-1, True, 0.5])
def test_fact_reservation_requires_a_count(tmp_path, value):
    home = House(tmp_path).apartment("planner")
    with pytest.raises(ValueError):
        Agent(home, recall_min_facts=value)
    with Agent(home) as agent, pytest.raises(ValueError):
        agent.recall("query", min_facts=value)


def test_changed_text_at_same_id_replaces_vector():
    def encode(batch):
        return [[1, 0] if text == "first" else [0, 1] for text in batch]

    index = SemanticIndex(encode)
    assert index.similarities("first", [(1, "first")]) == [1]
    assert index.similarities("first", [(1, "second")]) == [0]
    assert len(index._vectors) == 1


def test_shared_encoder_with_separate_indices(tmp_path):
    house = House(tmp_path)
    encode = Mock(side_effect=lambda batch: [[1, 0] for _ in batch])
    with (
        Agent(house.apartment("east"), encoder=encode) as east,
        Agent(house.apartment("west"), encoder=encode) as west,
    ):
        assert east.recall("query") == []
        assert east.learn("east fact") == west.learn("west fact") == 1
        assert not east.recall(" ")
        assert not east.recall("query", 0)
        encode.assert_not_called()
        assert east.recall("query")[0]["text"] == "east fact"
        assert west.recall("query")[0]["text"] == "west fact"
        assert [call.args[0] for call in encode.call_args_list] == [
            ["query", "east fact"],
            ["query", "west fact"],
        ]


@pytest.mark.parametrize(
    "bad",
    [
        [],
        [[1]],
        [[1], [1, 0]],
        [[1], [float("nan")]],
        [[1], [float("inf")]],
        [[1], [0]],
        ["12", "21"],
        [[1], ["1"]],
        [[1], [True]],
        [[1], b"1"],
        [[1], {1: 2}],
        {(1,): 0, (2,): 1},
    ],
)
def test_invalid_batches_fall_back_atomically(tmp_path, bad):
    encoder = Mock(side_effect=[bad, [[1], [1]]])
    with Agent(House(tmp_path).apartment("team"), encoder=encoder) as agent:
        agent.learn("launch")
        assert agent.recall("launch")[0]["score"] == 1
        assert agent.brain.last_retrieval == "lexical-fallback"
        assert agent.recall("launch")[0]["score"] == 1.05
        assert agent.brain.last_retrieval == "semantic"
        assert encoder.call_args.args[0] == ["launch", "launch"]


def test_failed_query_discards_warm_vectors_only_for_affected_agent(tmp_path):
    house = House(tmp_path)
    encoder = Mock(side_effect=[[[1], [1]], [[1], [1]], ["1"], [[1]], [[1], [1]]])
    with (
        Agent(house.apartment("east"), encoder=encoder) as east,
        Agent(house.apartment("west"), encoder=encoder) as west,
    ):
        east.learn("east fact")
        west.learn("west fact")
        east.recall("east")
        west.recall("west")
        assert east.recall("east")[0]["text"] == "east fact"
        assert east.brain.last_retrieval == "lexical-fallback"
        west.recall("west")
        assert west.brain.last_retrieval == "semantic"
        assert encoder.call_args.args[0] == ["west"]
        east.recall("east")
        assert east.brain.last_retrieval == "semantic"
        assert encoder.call_args.args[0] == ["east", "east fact"]


@pytest.mark.parametrize("scale", [5e-324, 1.7e308])
def test_cosine_is_invariant_to_vector_scale(scale):
    index = SemanticIndex(lambda _: (iter(v) for v in [(1, 0), (scale, scale)]))
    assert index.similarities("query", [(1, "fact")]) == pytest.approx([2**-0.5])


def test_floor_applies_before_reinforcement(tmp_path):
    home = House(tmp_path).apartment("team")
    with Agent(home) as agent:
        agent.learn("launch")
        for _ in range(10):
            agent.recall("launch")

    def encode(batch):
        return [[1, 0] if text == "query" else [3, 4] for text in batch]

    with Agent(home, encoder=encode, semantic_floor=0.65) as agent:
        assert agent.recall("query") == []
        assert agent.brain.last_retrieval == "semantic"
    with pytest.raises(ValueError):
        Agent(home, encoder=encode, semantic_floor=-1)


def test_missing_local_model_does_not_block_recall(tmp_path):
    with Agent(
        House(tmp_path).apartment("team"), encoder=LocalEncoder(tmp_path / "absent")
    ) as agent:
        agent.learn("launch")
        assert agent.recall("launch")[0]["text"] == "launch"
        assert agent.brain.last_retrieval == "lexical-fallback"


@pytest.mark.parametrize("retry", [False, True])
def test_relative_model_location_survives_directory_change(tmp_path, monkeypatch, retry):
    package = Mock()
    monkeypatch.setitem(sys.modules, "sentence_transformers", package)
    original = tmp_path / "first" / "model"
    other = tmp_path / "second" / "model"
    for directory in (original, other):
        directory.mkdir(parents=True)
    monkeypatch.chdir(original.parent)
    encoder = LocalEncoder("model")
    if retry:
        with pytest.raises(FileNotFoundError):
            encoder(["query"])
    for directory in (original, other):
        (directory / "modules.json").write_text(
            json.dumps([{"type": "sentence_transformers.models.Transformer", "path": ""}])
        )
    monkeypatch.chdir(other.parent)
    encoder(["query"])
    package.SentenceTransformer.assert_called_once()
    assert package.SentenceTransformer.call_args.args == (str(original.resolve()),)


def test_local_encoder_uses_only_offline_cpu_options(tmp_path, monkeypatch):
    package = Mock()
    monkeypatch.setitem(sys.modules, "sentence_transformers", package)
    modules = [
        {"type": "sentence_transformers.models.Transformer", "path": ""},
        {"type": "sentence_transformers.models.Normalize", "path": "empty"},
    ]
    manifest = tmp_path / "modules.json"
    manifest.write_text(json.dumps(modules))
    encoder = LocalEncoder(tmp_path)
    package.SentenceTransformer.assert_not_called()
    encoder(["a"])
    encoder(["b"])
    package.SentenceTransformer.assert_called_once_with(
        str(tmp_path.resolve()),
        device="cpu",
        trust_remote_code=False,
        local_files_only=True,
        token=False,
        model_kwargs={"use_safetensors": True},
    )
    modules[0]["path"] = ".."
    manifest.write_text(json.dumps(modules))
    with pytest.raises(ValueError):
        LocalEncoder(tmp_path)(["a"])
    modules[0] = {"type": "custom.Module", "path": ""}
    manifest.write_text(json.dumps(modules))
    with pytest.raises(ValueError):
        LocalEncoder(tmp_path)(["a"])
    assert package.SentenceTransformer.call_count == 1


@pytest.mark.parametrize("corrections", [False, True])
def test_partial_fallback_compares_the_same_inputs(corrections):
    from brainhouse.retrieval_probe import QUERIES, _paired_scores, probe

    def intermittent(batch):
        if batch[0] == QUERIES[0][0]:
            return [[1]] * len(batch)
        if batch[0] == QUERIES[-1][0]:
            return [[-1]] + [[1]] * (len(batch) - 1)
        raise RuntimeError

    baseline = probe(corrections=corrections)
    candidate = probe(intermittent, corrections=corrections)
    paired = _paired_scores(baseline, candidate)
    assert paired["total"] == 8
    assert paired["paired"] == 2
    assert candidate["fallbacks"] == 6
    for key in ("lexical_on_paired", "semantic_on_paired"):
        assert paired[key]["answerable"] == paired[key]["unanswerable"] == 1
        assert paired[key]["hit_at_1"] == 1
    assert paired["lexical_on_paired"]["empty_at_3"] == 0
    assert paired["semantic_on_paired"]["empty_at_3"] == 1
    assert paired["changes"]["empty_at_3"] == {"gained": [7], "lost": []}
    combined = paired["candidate_with_fallback"]
    assert combined["hit_at_1"] == baseline["scores"]["lexical"]["hit_at_1"] < 1
    assert combined["empty_at_3"] == 0.5
    with pytest.raises(ValueError, match="revision"):
        _paired_scores(baseline, dict(candidate, corrections=not corrections))
    candidate["cases"].reverse()
    with pytest.raises(ValueError, match="cases"):
        _paired_scores(baseline, candidate)


def test_inspection_preserves_lexical_fallback_and_filters(tmp_path):
    with Agent(House(tmp_path).apartment("team"), encoder=lambda batch: []) as agent:
        agent.learn("Pilot duration", kind="note")
        key = agent.learn("Pilot capacity")
        db = agent.brain.db
        db.execute("PRAGMA query_only=ON")
        hits = agent.brain.recall("Pilot", kinds=("fact",), reinforce=False)
        assert [hit["id"] for hit in hits] == [key]
        assert agent.brain.last_retrieval == "lexical-fallback"


def test_related_missing_pairs_only_completed_searches(monkeypatch, capsys):
    from brainhouse import retrieval_probe as probe

    def intermittent(batch):
        if batch[0] == probe.RELATED_MISSING[0][0]:
            return ["1"] * len(batch)
        return [[-1]] + [[1]] * (len(batch) - 1)

    monkeypatch.setenv("BRAINHOUSE_ENCODER_DIR", "unused")
    factory = Mock(return_value=intermittent)
    monkeypatch.setattr(probe, "LocalEncoder", factory)
    probe.main(["--related-missing", "--corrections"])
    report = json.loads(capsys.readouterr().out)
    for suffix in ("", "_corrected"):
        comparison = report["comparison" + suffix]
        assert comparison["total"] == 6
        assert comparison["paired"] == 5
        assert comparison["semantic_on_paired"]["empty_at_3"] == 1
        assert comparison["candidate_with_fallback"]["empty_at_3"] == 5 / 6
        assert comparison["candidate_with_fallback"]["hit_at_1"] is None
        assert report["candidate" + suffix]["fallbacks"] == 1
    probe.main(["--related-missing", "--words"])
    words = json.loads(capsys.readouterr().out)
    assert words["words"]["scores"]["words"]["unanswerable"] == 6
    factory.assert_called_once()
    with pytest.raises(SystemExit):
        probe.main(["--related-missing", "--routes"])


def test_probe_reports_fallback_separately():
    from brainhouse.retrieval_probe import _paired_scores, probe

    baseline = probe()
    failed = probe(lambda batch: [])
    assert baseline["scores"]["lexical"] == failed["scores"]["lexical-fallback"]
    assert failed["fallbacks"] == len(failed["cases"])
    assert "semantic" not in failed["scores"]
    paired = _paired_scores(baseline, failed)
    assert paired["paired"] == 0
    assert all(
        not indices for metric in paired["changes"].values() for indices in metric.values()
    )
    assert paired["lexical_on_paired"]["hit_at_1"] is None
    assert paired["semantic_on_paired"]["empty_at_3"] is None
    assert paired["candidate_with_fallback"] == baseline["scores"]["lexical"]
    tied = probe(lambda batch: [[1] for _ in batch])
    scores = tied["scores"]["semantic"]
    assert scores["hit_at_1"] == 2 / 6
    assert scores["hit_at_3"] == 4 / 6
    assert scores["empty_at_3"] == 0


@pytest.mark.parametrize("encoder", [None, lambda batch: []], ids=["lexical", "fallback"])
def test_lexical_floor_rejects_reinforced_weak_match(tmp_path, encoder):
    home = House(tmp_path).apartment("team")
    with Agent(home) as agent:
        agent.learn("The aircraft departs at noon.")
        for _ in range(11):
            agent.recall("aircraft departs")
        assert agent.recall("What is the price of coffee?")[0]["score"] > 0.15
    with Agent(home, encoder=encoder, lexical_floor=0.15) as agent:
        before = agent.brain.db.execute("SELECT energy FROM nodes").fetchone()
        assert agent.recall("What is the price of coffee?") == []
        assert before == agent.brain.db.execute("SELECT energy FROM nodes").fetchone()
        assert agent.recall("aircraft departs")


def test_lexical_floor_boundaries_and_independent_semantic_floor(tmp_path):
    home = House(tmp_path).apartment("team")
    for bad in (-1, 1.1, float("nan")):
        with pytest.raises(ValueError, match="lexical_floor"):
            Agent(home, lexical_floor=bad)
    with Agent(home, lexical_floor=1) as agent:
        agent.learn("0 1")
        assert not agent.recall("0 1")
    with Agent(home, lexical_floor=1, encoder=lambda batch: [[1]] * len(batch)) as agent:
        assert agent.recall("0 1")
        assert agent.brain.last_retrieval == "semantic"


def test_sweep_keeps_missing_answer_groups_separate():
    from brainhouse.retrieval_probe import lexical_sweep

    rows = lexical_sweep()
    assert [r["floor"] for r in rows] == [0, 0.1, 0.15, 0.3]
    for row in rows:
        original = row["original"]["scores"]["lexical"]
        related = row["related_missing"]["scores"]["lexical"]
        assert (original["answerable"], original["unanswerable"]) == (6, 2)
        assert related["answerable"] == 0 and related["unanswerable"] == 6
        assert related["hit_at_1"] is None
    assert rows[0]["original"]["scores"]["lexical"]["hit_at_3"] == 4 / 6
    assert rows[2]["original"]["scores"]["lexical"]["hit_at_3"] == 2 / 6
    assert rows[2]["original"]["scores"]["lexical"]["empty_at_3"] == 1
    assert rows[2]["related_missing"]["scores"]["lexical"]["empty_at_3"] == 1 / 6


def test_shared_word_control_preserves_paired_questions_and_rank_order():
    from brainhouse.retrieval_probe import word_overlap

    report = word_overlap()
    feedback = report["feedback"]
    facts = feedback["facts"]
    hashed, frozen, words = (feedback[key] for key in ("hashed", "frozen", "words"))
    outage = feedback["simulated_outage"]
    guarded = feedback["simulated_outage_guarded"]
    for enabled, disabled in ((outage, guarded), (hashed, frozen)):
        for left, right in zip(enabled["history"], disabled["history"], strict=True):
            assert left["reinforced"] == {"first": True, "second": True}
            assert right["reinforced"] == {"first": False, "second": False}
            assert left == {**right, "reinforced": left["reinforced"]}
    for arm in (outage, guarded, hashed, frozen, words):
        assert arm["final"]["reinforced"] == {"first": False, "second": False}
    assert all(
        step["reinforced"] == {"first": False, "second": False} for step in words["history"]
    )
    for step in outage["history"]:
        assert set(step["backends"].values()) == {"lexical-fallback"}
    assert outage["after"] == hashed["after"]
    assert guarded["after"] == frozen["initial"]
    assert outage["final"]["sources"] == hashed["final"]["sources"]
    assert guarded["final"]["sources"] == frozen["final"]["sources"]
    assert hashed["initial"] == frozen["initial"] == frozen["after"]
    assert hashed["initial"][0]["record"] == "museum"
    assert hashed["after"][0]["record"] == "batteries"
    assert len(hashed["history"]) == len(feedback["questions"]) == 5
    for question, step in zip(feedback["questions"], hashed["history"], strict=True):
        assert not set(question.lower().rstrip("?").split()).intersection(
            facts["batteries"].lower().rstrip(".").split()
        )
        assert step["sources"] == {"first": ["batteries"], "second": ["batteries"]}
    assert words["initial"] == words["after"]
    assert all(step["sources"] == {"first": [], "second": []} for step in words["history"])
    for arm, record in ((hashed, "batteries"), (frozen, "museum"), (words, "museum")):
        assert arm["final"]["decision"] == facts[record]
        assert arm["final"]["sources"] == {"first": [record], "second": [record]}

    groups = report["groups"]
    assert groups["original"]["successes"] == {"baseline": 4, "overlap": 3}
    assert groups["original_missing"]["successes"] == {"baseline": 0, "overlap": 0}
    for name, count in {
        "direct": 6,
        "paraphrase": 1,
        "related_missing": 0,
        "unrelated": 1,
    }.items():
        assert len(groups[name]["cases"]) == 6
        assert groups[name]["successes"] == {"baseline": count, "overlap": count}
    for name, group in groups.items():
        facts = report["original_facts" if name.startswith("original") else "facts"]
        for case in group["cases"]:
            words = set(case["query"].lower().rstrip("?").split())
            for label in case["overlap"]:
                assert words.intersection(facts[label].lower().rstrip(".").split())
            retained = [label for label in case["baseline"] if label in case["overlap"]]
            assert retained == case["overlap"][: len(retained)]


def test_history_interleaving_skips_duplicates_and_reuses_empty_slots():
    from brainhouse.retrieval_probe import _history_terms, _interleave

    assert _history_terms(
        "Compare the current support capacity with the maple pilot decision."
    ) == ("capacity", "maple")
    assert _history_terms("What did the maple and birch pilot councils recommend?") == (
        "maple",
        "birch",
    )
    with pytest.raises(ValueError, match="template"):
        _history_terms("What happened?")
    assert _interleave([1, 2, 3], [1, 4, 5], 5) == [1, 4, 2, 5, 3]
    assert _interleave([], [2, 2, 1], 5) == [2, 1]
    assert _interleave([1, 2], [3, 4], 3) == [1, 3, 2]
    assert _interleave([1], [1], 0) == []


def test_history_probe_requires_both_sources_after_reopening(monkeypatch):
    from brainhouse.retrieval_probe import history_probe

    original = Agent.recall
    reads = []

    def inspect(agent, *args, **kwargs):
        if kwargs.get("reinforce") is False:
            agent.brain.db.execute("PRAGMA query_only=ON")
            reads.append(agent)
        return original(agent, *args, **kwargs)

    monkeypatch.setattr(Agent, "recall", inspect)
    report = history_probe()
    assert len(reads) == 16 * (5 + 1 + 2) + 4 * 2
    assert all(agent is reads[0] for agent in reads)
    summary = report["summary"]
    assert summary["pair"]["complete_at_5"] == {
        "default": 3,
        "one_fact": 3,
        "four_facts": 0,
        "episodes": 6,
        "facts": 0,
        "pooled": 6,
        "interleaved": 6,
    }
    assert summary["pair"]["complete_at_2"]["default"] == 0
    assert summary["pair"]["complete_at_2"]["episodes"] == 6
    assert summary["paraphrase"]["complete_at_2"]["default"] == 6
    assert summary["mixed"]["complete_at_5"] == {
        "default": 2,
        "one_fact": 2,
        "four_facts": 3,
        "episodes": 0,
        "facts": 0,
        "split": 0,
        "pooled": 1,
        "interleaved": 4,
    }
    assert "split" not in summary["mixed"]["complete_at_2"]
    for case in report["cases"]:
        assert len(set(case["required"])) == 2
        assert all(term in case["query"] for term in case["terms"])
        merged = case["ranked"]["interleaved"]
        assert len(merged) == len(set(merged))
        assert set(case["required"]) <= set(merged)
        assert set(case["required"]).issubset(merged[:2]) == (case["group"] != "mixed")
        assert all(len(ids) <= 5 for ids in case["ranked"].values())
    reverse = history_probe(reverse=True)
    assert reverse["record_ids"] != report["record_ids"]
    assert reverse["summary"] == summary


def _check_wording_control(control):
    rows = control["cases"]
    assert len(rows) == 36
    assert len({(r["variant"], r["reverse"], r["state"]) for r in rows}) == 36
    for row in rows:
        if row["state"] != "complete":
            assert row["decisions"] is None
            assert set(row["results"].values()) == {"unverified"}
            continue
        before, after = row["decisions"]
        assert (after if row["reverse"] else before) == "Invite 12 users."
        results = row["results"]
        if row["variant"] in ("unseen", "condition"):
            assert results["directive"] == "unverified"
        else:
            assert results["directive"] == row["expected"]
        if row["variant"] in ("negation", "condition"):
            assert results["number"] == "confirmed" and row["expected"] == "changed"
    summary = control["summary"]
    assert summary["literal"]["false_change"] == 4
    assert summary["number"]["false_confirmation"] == 4
    assert summary["directive"]["abstained"] == 4
    for scores in summary.values():
        assert scores["correct"] == 8
        assert scores["declined"] == 24
        assert sum(scores.values()) == 36


def _check_partial_updates(partial):
    assert partial["retirement_scope"] == "changed_topics_only"
    assert len(partial["cases"]) == 6 * 6 * 5 * 2 * 2
    assert len({tuple(row["swapped"]) for row in partial["cases"]}) == 6
    for row in partial["cases"]:
        assert row["changes"] == sum(name in row["query"] for name in row["swapped"])
        if row["retired"] and row["policy"] == "latest_copy":
            assert not set(row["ranked"]).intersection(row["superseded"])
    assert len(partial["summary"]) == 3 * 5 * 2 * 2
    for cell in partial["summary"]:
        n = 24 if cell["changes"] == 1 else 6
        assert cell["questions"] == n == sum(cell[k] for k in ("correct", "wrong", "unknown"))
        if cell["policy"] not in ("episodes", "latest_copy"):
            continue
        latest = cell["policy"] == "latest_copy"
        if cell["retired"]:
            assert cell["correct"] == n
            assert cell["correct_with_both"] == (n if latest or cell["changes"] == 2 else 0)
        elif cell["changes"] == 1:
            if cell["budget"] == 2:
                assert (cell["correct"], cell["wrong"], cell["unknown"]) == (8, 4, 12)
                assert cell["correct_with_both"] == (8 if latest else 0)
            else:
                assert cell["unknown"] == n
                assert cell["both_current"] == (n if latest else 0)


def test_unverified_new_decisions_cannot_trigger_retirement(monkeypatch):
    from brainhouse import retrieval_probe

    def missing(key, agents, *, expected_task, verify_history):
        assert verify_history
        return None

    monkeypatch.setattr(retrieval_probe, "read_round_decision", missing)
    checks = {}
    template = "Pilot capacity: how many users can we invite for the {} pilot?"
    before, after = retrieval_probe._decision_history(
        {"harbor": 12, "ridge": 8},
        {"harbor": 8, "ridge": 12},
        "same",
        (template, template),
        partial=True,
        reviews=checks,
    )
    assert checks == {"harbor": "unverified", "ridge": "unverified"}
    assert before[0]
    assert [dict(r, retired=True) for r in before[0]] == after[0]


def test_remaining_proposal_depends_on_delivered_vote_and_total():
    from brainhouse.pilot import MissingCapacity
    from brainhouse.retrieval_probe import _INITIAL, _RemainingReviewer

    def vote(n, task=_INITIAL):
        return json.dumps(
            {"task": task, "synthesis": f"Invite {n} users.", "my_final": "cap=99"}
        )

    def proposal(*lines):
        return _RemainingReviewer()("propose", "\n".join(lines))

    total = "Total capacity: 15"
    assert proposal(total, vote(4), vote(2, "Other")) == "cap=11"
    assert proposal(total, vote(9)) == "cap=6"
    assert proposal("Total capacity: 8", vote(9)) == "cap=0"
    for notes in (
        (total,),
        (vote(9),),
        (total, vote(9, "Other")),
        (total, vote(9), vote(4)),
        (total, total, vote(4)),
        ("Pilot capacity: 8", vote(9)),
    ):
        with pytest.raises(MissingCapacity):
            proposal(*notes)


def test_history_answers_use_delivered_decisions_only(capsys, monkeypatch):
    from brainhouse import retrieval_probe

    monkeypatch.setenv("BRAINHOUSE_ENCODER_DIR", "unused")
    monkeypatch.setattr(retrieval_probe, "LocalEncoder", Mock(side_effect=AssertionError))
    read = retrieval_probe.read_round_decision
    keys = set()

    def observe(key, agents, *, expected_task, verify_history=False):
        keys.add(key)
        assert len(agents) == 2
        for agent in agents:
            assert agent.respond is None
            assert agent.brain.db.execute("PRAGMA query_only").fetchone()[0]
        return read(key, agents, expected_task=expected_task, verify_history=verify_history)

    monkeypatch.setattr(retrieval_probe, "read_round_decision", observe)
    retrieval_probe.main(["--history-answers"])
    raw = capsys.readouterr().out
    assert len(keys) == 96 + 16 + 24 + 36 + 64 + 48 + 60 + 12
    assert all(str(key) not in raw and key.hex not in raw for key in keys)
    report = json.loads(raw)
    incomplete = report["incomplete_votes"]
    assert set(incomplete) == {"ranked", "keyed_local", "keyed_roster", "required", "preflight"}
    matched = None
    for policy, correct, unsupported, calls, published in (
        ("ranked", 2, 4, 8, 8),
        ("keyed_local", 4, 0, 12, 4),
        ("keyed_roster", 4, 0, 4, 0),
        ("required", 4, 0, 0, 0),
        ("preflight", 4, 0, 0, 0),
    ):
        group = incomplete[policy]
        assert group["complete"] == 4 and group["incomplete"] == 8
        assert group["verified_correct"] == correct
        assert group["abstained"] == 8 - unsupported
        assert group["unsupported"] == unsupported
        assert group["proposal_calls_on_incomplete"] == calls
        assert group["published_on_incomplete"] == published
        schedules = [(r["initial"], r["other_vote"], r["missing"]) for r in group["cases"]]
        if matched is None:
            matched = schedules
        assert schedules == matched and len(schedules) == 12
        for row in group["cases"]:
            if row["missing"] is None:
                assert row["verified"] and row["published"] == row["proposal_calls"] == 2
                if policy != "ranked":
                    assert row["both_sources"] and row["answer"] == row["expected"]
            else:
                assert row["expected"] is None
                if policy != "ranked":
                    assert row["answer"] is None and not row["verified"]
                if policy in ("required", "preflight"):
                    assert row["proposal_calls"] == row["published"] == 0
    repeated = report["repeated_task"]
    assert set(repeated) == {"ranked", "recent", "keyed"}
    for policy, group in repeated.items():
        keyed = policy == "keyed"
        assert group["verified_correct"] == (8 if keyed else 4)
        assert group["wrong_round"] == group["unsupported"] == (0 if keyed else 4)
        assert len(group["cases"]) == 16
        for row in group["cases"]:
            if row["answer"] is None:
                assert row["corrected"] and row["outcome"] == "stale"
                assert row["published"] == 0
            else:
                assert row["verified"] and row["published"] == 2
                if keyed:
                    assert row["both_sources"] and not row["corrected"]
                if policy == "recent":
                    assert row["both_sources"] == (row["other_vote"] == "before")
                approved = min(row["initial"] if row["both_sources"] else row["alternate"])
                assert row["answer"] == min(row["totals"]) - approved
    remaining = report["remaining"]
    assert set(remaining) == {"facts", "episodes", "mixed", "filtered"}
    for policy, group in remaining.items():
        mixed = policy in ("mixed", "filtered")
        assert group["verified_correct"] == (8 if mixed else 0)
        assert group["unsupported"] == 0
        assert len(group["cases"]) == 16
        assert (
            len({(*r["initial"], *r["totals"], r["corrected"]) for r in group["cases"]}) == 16
        )
        for row in group["cases"]:
            available = mixed and not row["corrected"]
            assert row["published"] == (2 if available else 0)
            assert row["verified"] == row["both_sources"] == available
            if available:
                assert row["outcome"] == "answered"
                assert row["answer"] == max(0, min(row["totals"]) - min(row["initial"]))
            else:
                assert row["answer"] is None
                stale = row["corrected"] and policy != "facts"
                assert row["outcome"] == ("stale" if stale else "missing")
    _check_wording_control(report["wording_control"])
    _check_partial_updates(report["partial"])
    reviewed = report["reviewed"]
    assert reviewed["retirement_scope"] == "verified_text_changes"
    assert len(reviewed["reviews"]) == 24
    for check in reviewed["reviews"]:
        expected = "changed" if check["pilot"] in check["swapped"] else "confirmed"
        assert check["result"] == expected
    assert reviewed["cases"] == report["partial"]["cases"]
    assert reviewed["summary"] == report["partial"]["summary"]
    stable = report["unchanged"]
    assert stable["receipts"]["summary"] == {
        "latest": {"correct": 8},
        "previous": {"declined": 8},
        "pending": {"declined": 8},
    }
    for group in (report, report["mixed"], stable, stable["mixed"]):
        for cell in group["summary"]:
            assert cell["correct"] == cell["correct_with_both"] + cell["correct_without_both"]
            assert cell["correct_with_both"] <= cell["both_current"]
            if group is report or group is report["mixed"]:
                assert cell["correct_without_both"] == 0
    comparisons = {"latest_copy", "latest_episode"}
    controls = [cell for cell in stable["summary"] if cell["policy"] in comparisons]
    assert len(controls) == 8
    for cell in controls:
        if cell["policy"] == "latest_copy":
            assert cell["correct_with_both"] == cell["correct"] == 6
        else:
            expected = 3 if cell["budget"] == 2 else 6
            assert cell["correct"] == expected
            assert cell["correct_with_both"] == (expected if cell["retired"] else 0)
    for case in stable["cases"]:
        if case["policy"] == "latest_copy":
            assert set(case["required"]) <= set(case["ranked"])
            assert set(case["superseded"]).isdisjoint(case["ranked"])
    for group, expected_hits in ((stable, 0), (stable["mixed"], 1)):
        for retired in (False, True):
            cells = [
                cell
                for cell in group["summary"]
                if cell["retired"] == retired and cell["policy"] not in comparisons
            ]
            correct = [
                row
                for row in group["cases"]
                if row["retired"] == retired
                and row["outcome"] == "correct"
                and row["policy"] not in comparisons
            ]
            assert len(correct) == sum(cell["correct"] for cell in cells) == 14
            assert sum(cell["correct_with_both"] for cell in cells) == (14 if retired else 0)
            for row in correct:
                assert row["answer"] == row["expected"]
                assert len(set(row["required"]).intersection(row["ranked"])) == (
                    2 if retired else expected_hits
                )
                old = row["superseded"] if group is stable else [row["superseded"]]
                assert (
                    set(old).isdisjoint(row["ranked"])
                    if retired
                    else set(old) <= set(row["ranked"])
                )
    receipts = report["receipts"]
    assert receipts["summary"] == {
        "latest": {"correct": 48},
        "previous": {"declined": 48},
        "pending": {"declined": 48},
    }
    assert len(receipts["cases"]) == 144
    conditions = set()
    for row in receipts["cases"]:
        conditions.add(
            (row["wording"], row["reverse"], row["pilot"], row["retired"], row["lookup"])
        )
        assert row["outcome"] == ("correct" if row["lookup"] == "latest" else "declined")
    assert len(conditions) == 144
    assert report["model_requests"] == 0
    assert len(report["cases"]) == 432
    summary = {
        (row["wording"], row["retired"], row["policy"], row["budget"]): row
        for row in report["summary"]
    }
    assert len(summary) == 36
    for key, totals in summary.items():
        wording, retired, policy, budget = key
        assert totals["correct"] + totals["wrong"] + totals["unknown"] == 12
        if policy == "four_facts":
            assert totals["unknown"] == 12
        if policy == "episodes" and retired:
            assert totals["correct"] == 12
        if policy == "episodes" and not retired and budget == 5:
            assert totals["both_current"] == totals["unknown"] == 12
    assert summary["direct_last", False, "episodes", 2]["wrong"] == 4
    assert summary["direct_first", False, "episodes", 2]["correct"] == 4
    for case in report["cases"]:
        assert len(case["ranked"]) <= case["budget"]
        if case["retired"]:
            assert set(case["superseded"]).isdisjoint(case["ranked"])
        if case["outcome"] == "correct":
            assert set(case["required"]).issubset(case["ranked"])
            assert case["answer"] == case["expected"]
        if case["outcome"] == "wrong":
            assert set(case["superseded"]).issubset(case["ranked"])
            assert case["answer"] != case["expected"]
    mixed = report["mixed"]
    assert len(mixed["cases"]) == 360
    assert len(mixed["summary"]) == 12
    for cell in mixed["summary"]:
        assert cell["correct"] + cell["wrong"] + cell["unknown"] == 24
        assert cell["abstained"] == 6 and cell["unsupported"] == 0
        if cell["retired"]:
            assert cell["both_versions"] == cell["wrong"] == 0
        if cell["policy"] == "interleaved":
            assert cell["both_current"] == 24
            if cell["retired"]:
                assert cell["correct"] == 24
            else:
                assert cell["both_versions"] == cell["unknown"] == 24
        if cell["backend"] == "words" and cell["policy"] == "default":
            assert cell["wrong"] == (0 if cell["retired"] else 16)
    for row in mixed["cases"]:
        visible = set(row["ranked"])
        assert len(visible) == len(row["ranked"]) <= 5
        if row["retired"]:
            assert row["superseded"] not in visible
        if row["expected"] is None:
            assert row["answer"] is None and row["outcome"] == "abstained"
            assert row["required"][1] is None
        elif row["outcome"] == "correct":
            assert row["answer"] == row["expected"]
            assert set(row["required"]) <= visible
        elif row["outcome"] == "wrong":
            assert row["answer"] != row["expected"]
            assert row["superseded"] in visible and row["required"][1] not in visible
        else:
            assert row["outcome"] == "unknown" and row["answer"] is None
    with pytest.raises(SystemExit) as exc:
        retrieval_probe.main(["--history-answers", "--history"])
    assert exc.value.code == 2


def test_mixed_reader_needs_a_measurement_and_an_unambiguous_named_decision():
    from brainhouse.retrieval_probe import _read_decisions

    def read(*notes):
        prompt = "\n".join(
            [
                "Compare the current support capacity with the maple pilot decision.",
                "Make an independent proposal.",
                *notes,
            ]
        )
        return _read_decisions("propose", prompt)

    def decision(name, value):
        return json.dumps(
            {
                "task": f"Review the invitation count for the {name} pilot.",
                "synthesis": f"Invite {value} users.",
            }
        )

    fact = "Pilot capacity: 40"
    zero = decision("maple", 0)
    assert read(fact, zero) == "[40, 0]"
    assert read(zero) == read(fact, decision("ridge", 0)) == "unknown"
    assert read(fact, zero, decision("maple", 1)) == "unknown"
    assert read(fact, zero, "Pilot capacity: 39") == "unknown"


def test_word_search_and_fallback_share_existing_store(tmp_path):
    home = House(tmp_path).apartment("reader")
    with pytest.raises(ValueError, match="lexical_mode"):
        Agent(home, lexical_mode="unknown")
    with Agent(home) as writer:
        old = writer.learn("red red blue")
        current = writer.correct_fact(old, "blue red red")
        writer.learn("blue")
        writer.learn("...")
        rows = writer.brain.db.execute("SELECT * FROM nodes ORDER BY id").fetchall()

    for encoder, expected in (
        (None, "words"),
        (Mock(side_effect=ValueError), "words-fallback"),
    ):
        with Agent(home, lexical_mode="words", encoder=encoder) as reader:
            hits = reader.recall("RED blue red", reinforce=False)
            assert reader.brain.last_retrieval == expected
            assert [hit["score"] for hit in hits] == [1, 0.447]
            assert hits[0]["id"] == current
            assert not reader.recall("...", reinforce=False)
            assert not reader.recall("green", reinforce=False)
            assert reader.brain.db.execute("SELECT * FROM nodes ORDER BY id").fetchall() == rows
    with Agent(home, lexical_mode="words", lexical_floor=0.5) as reader:
        assert len(reader.recall("red red blue")) == 1
        assert reader.recall("blue red red")[0]["score"] == 1.05


def test_word_search_tradeoff():
    from brainhouse.retrieval_probe import history_probe, probe

    report = history_probe(lexical_mode="words")
    assert report["backend"] == "words"
    for group in report["summary"].values():
        assert group["complete_at_5"]["default"] == group["queries"]
    assert report["summary"]["mixed"]["complete_at_2"]["default"] == 4
    assert report["summary"]["mixed"]["complete_at_2"]["pooled"] == 0
    assert report["summary"]["mixed"]["complete_at_2"]["interleaved"] == 4
    assert all(
        group["complete_at_2"]["interleaved"] == group["queries"]
        for group in report["summary"].values()
    )
    assert report["summary"]["pair"]["complete_at_2"]["default"] == 0
    assert probe(lexical_mode="words")["scores"]["words"]["hit_at_3"] == 3 / 6
    failed = probe(Mock(side_effect=ValueError), lexical_mode="words")
    assert failed["fallbacks"] == len(failed["cases"])


def test_word_permutations_keep_insertion_order(tmp_path):
    with Agent(House(tmp_path).apartment("colors"), lexical_mode="words") as agent:
        first = agent.learn("green green green red blue")
        second = agent.learn("red blue green green green")
        hits = agent.recall("red blue green", reinforce=False)
        assert [h["id"] for h in hits] == [first, second]


def test_proposal_can_skip_reinforcement(tmp_path):
    responder = Mock(return_value="ok")
    with Agent(House(tmp_path).apartment("dispatch"), respond=responder) as agent:
        key = agent.learn("cargo")
        hits = []
        with pytest.raises(TypeError, match="reinforce"):
            agent.propose("cargo", reinforce=0)
        responder.assert_not_called()
        for flag in (False, False, True, False):
            assert agent.propose("cargo", reinforce=flag, on_recall=hits.extend) == "ok"
        assert responder.call_count == 4
        assert [hit["id"] for hit in hits] == [key] * 4
        assert [hit["score"] for hit in hits] == [1, 1, 1, 1.05]


def test_opposite_routes_use_actual_proposal_evidence():
    from brainhouse.retrieval_probe import route_probe

    report = route_probe()
    assert len(report["cases"]) == 256
    for case in report["cases"]:
        (hit,) = case["hits"]
        assert case["records"][hit["id"]].endswith(f" at {case['answer']}.")
        if case["mode"] == "words":
            assert hit["id"] == 1
        if case["group"] == "structured":
            assert case["query"].startswith("from ")
            assert case["expected"] not in case["query"]
        else:
            assert case["task"] == case["query"]
    for mode, expected in (("hashed", [32, 32, 14, 32]), ("words", [16] * 4)):
        summary = report["summary"][mode]
        groups = ("direct", "destination_first", "paraphrase", "structured")
        for name, correct in zip(groups, expected, strict=True):
            assert summary[name] == {"trials": 32, "correct": correct, "unknown": 0}

    evidence = report["evidence"]
    assert len(evidence["cases"]) == 192
    for row in evidence["cases"]:
        _, _, _, origin, _, destination = row["task"].rstrip("?").split()
        hits = row["retrieved"]
        assert len(hits) <= 3
        assert (row["expected"] is None) == (row["group"] != "scheduled")
        assert row["answers"]["copy_first"] == (hits[0][2] if hits else "unknown")
        for k, key in ((1, "check_first"), (3, "check_three")):
            matches = [t for a, b, t in hits[:k] if (a, b) == (origin, destination)]
            assert row["answers"][key] == (matches[0] if matches else "unknown")
        assert row["filtered_first"] == (row["expected"] or "unknown")
        expected_hits = [[origin, destination, row["expected"]]] if row["expected"] else []
        assert row["filtered_hits"] == expected_hits
        assert row["answers"]["check_three"] == (row["expected"] or "unknown")
    assert len(evidence["summary"]) == 6
    for result in evidence["summary"]:
        assert result["trials"] == 32
        errors = (17, 32, 16) if result["mode"] == "hashed" else (16, 32, 0)
        index = ("scheduled", "unlisted_pair", "unseen_places").index(result["group"])
        assert result["copy_first"]["wrong"] == errors[index]
        assert result["check_first"]["wrong"] == result["check_three"]["wrong"] == 0


def test_route_reader_rejects_conflicting_times():
    from brainhouse.retrieval_probe import _checked_departure

    task = "Which shipment leaves orchard for pier?"
    note = "Cargo from orchard to pier departs at dawn."
    assert _checked_departure(task, []) == "unknown"
    assert _checked_departure(task, [note, note]) == "dawn"
    assert _checked_departure(task, [note, note.replace("dawn", "noon")]) == "unknown"


def test_accept_before_encoding_and_fallback(tmp_path):
    calls = []

    def broken(batch):
        calls.append(batch)
        raise RuntimeError

    with Agent(House(tmp_path).apartment("reader"), encoder=broken) as agent:
        agent.learn("cargo west")
        agent.learn("cargo east")
        agent.learn("cargo east history", "episode")
        seen = []

        def east(kind, text):
            seen.append((kind, text))
            return text.endswith("east")

        hits = agent.recall("cargo", kinds=("fact",), accept=east)
        assert seen == [("fact", "cargo west"), ("fact", "cargo east")]
        assert calls == [["cargo", "cargo east"]]
        assert [h["id"] for h in hits] == [2]
        assert agent.brain.last_retrieval == "lexical-fallback"
        assert agent.recall("cargo", accept=lambda *_: False) == []
        assert len(calls) == 1


@pytest.mark.parametrize("distinct", [True, False])
def test_recent_episode_uses_only_eligible_episode_slots(tmp_path, distinct):
    def encode(batch):
        return [[0, 1] if t == "unrelated" else [1, 0] for t in batch]

    with Agent(
        House(tmp_path).apartment("reviewer"),
        encoder=encode,
        distinct_episodes=distinct,
        respond=lambda stage, prompt: prompt,
    ) as agent:
        old = agent.learn("old", "episode")
        fact = agent.learn("fact")
        copy = agent.learn("repeated", "episode")
        note = agent.learn("memo", "note")
        newest = agent.learn("repeated", "episode")
        agent.learn("filtered", "episode")
        agent.learn("unrelated", "episode")

        def allowed(kind, text):
            return text != "filtered"

        def inspect(recent):
            return [
                h["id"]
                for h in agent.recall(
                    "query", 7, accept=allowed, prefer_latest_episode=recent, reinforce=False
                )
            ]

        assert inspect(False) == [old, fact, copy, note] + ([] if distinct else [newest])
        assert inspect(True) == [newest, fact, old, note] + ([] if distinct else [copy])
        refs = []
        agent.propose(
            "query",
            on_recall=refs.extend,
            recall_policy=RecallPolicy(
                k=2, min_facts=1, accept=allowed, prefer_latest_episode=True
            ),
        )
        assert [h["id"] for h in refs] == [newest, fact]
        assert agent.brain.db.execute(
            "SELECT id FROM nodes WHERE energy > 1 ORDER BY id"
        ).fetchall() == [(fact,), (newest,)]
        assert (
            agent.recall("query", 1, min_facts=1, prefer_latest_episode=True)[0]["id"] == fact
        )
        with pytest.raises(TypeError):
            agent.recall("query", prefer_latest_episode=1)
        with pytest.raises(TypeError):
            RecallPolicy(prefer_latest_episode="false")


@pytest.mark.parametrize("distinct", [False, True])
def test_latest_copy_keeps_text_rank_and_uses_actual_source_score(tmp_path, distinct):
    with Agent(
        House(tmp_path).apartment("team"),
        encoder=lambda batch: [[1]] * len(batch),
        distinct_episodes=distinct,
    ) as agent:
        old = agent.learn("north", "episode")
        fact = agent.learn("north")
        other = agent.learn("south", "episode")
        agent.recall("query", 1)
        new = agent.learn("north", "episode")
        recent = agent.learn("south", "episode")
        retired = agent.learn("north", "episode")
        agent.retire_episode(retired)
        hits = agent.recall("query", 3, prefer_latest_copy=True)
        assert [h["id"] for h in hits] == [new, fact, recent]
        assert hits[0]["score"] == 1.0
        assert dict(agent.brain.db.execute("SELECT id,energy FROM nodes")) == {
            old: 1.1,
            fact: 1.1,
            other: 1.0,
            new: 1.1,
            recent: 1.1,
            retired: 1.0,
        }
        hits = agent.recall(
            "query",
            2,
            prefer_latest_copy=True,
            prefer_latest_episode=True,
            min_facts=1,
            reinforce=False,
        )
        assert [h["id"] for h in hits] == [recent, fact]
        with pytest.raises(TypeError, match="prefer_latest_copy"):
            agent.recall("query", prefer_latest_copy=1)
        with pytest.raises(TypeError, match="prefer_latest_copy"):
            RecallPolicy(prefer_latest_copy=1)


def test_paired_changes_expose_offsetting_errors():
    from brainhouse.retrieval_probe import _paired_scores

    def result(backend, orders):
        return dict(
            corrections=False,
            cases=[
                dict(
                    query=str(i),
                    expected="a" if i < 3 else None,
                    ranked=list(order),
                    backend=backend,
                )
                for i, order in enumerate(orders)
            ],
        )

    report = _paired_scores(
        result("lexical", ["a", "b", "bca", ""]), result("semantic", ["b", "a", "ba", "b"])
    )
    assert report["lexical_on_paired"]["hit_at_1"] == report["semantic_on_paired"]["hit_at_1"]
    assert report["changes"] == {
        "hit_at_1": {"gained": [1], "lost": [0]},
        "hit_at_3": {"gained": [1], "lost": [0]},
        "mrr_at_3": {"gained": [1, 2], "lost": [0]},
        "empty_at_3": {"gained": [], "lost": [3]},
    }


def test_word_report_preserves_original_question_numbers(capsys):
    from brainhouse.retrieval_probe import main

    main(["--words", "--corrections"])
    report = json.loads(capsys.readouterr().out)
    assert report["words_changes"]["hit_at_3"]["lost"] == [2]
    assert report["words_changes"]["hit_at_1"]["lost"] == []
    assert report["words_changes_corrected"]["hit_at_1"]["lost"] == [2]
    assert report["baseline"]["cases"][2]["expected"] == "library"


def test_multilingual_pairings_hold_question_targets_and_record_order_fixed(
    monkeypatch, capsys
):
    from brainhouse import retrieval_probe as probe

    monkeypatch.setenv("BRAINHOUSE_ENCODER_DIR", "unused")
    factory = Mock(side_effect=AssertionError)
    monkeypatch.setattr(probe, "LocalEncoder", factory)
    probe.main(["--multilingual", "--words"])
    factory.assert_not_called()
    report = json.loads(capsys.readouterr().out)
    assert "han_control" in report
    stores = report["stores"]
    assert set(stores) == {"en", "es", "zh-CN"}
    labels = list(stores["en"])
    assert len(labels) == 6 and all(list(records) == labels for records in stores.values())
    assert "博物馆" in stores["zh-CN"]["museum"]
    assert "puente" in stores["es"]["bridge"]
    pairs = {(item["records"], item["questions"]): item for item in report["pairs"]}
    assert len(pairs) == len(report["pairs"]) == 9
    for (language, questions), pair in pairs.items():
        assert "candidate" not in pair
        reference = pairs[questions, questions]["baseline"]["cases"]
        for mode in ("baseline", "words", "han_bigrams"):
            rows = pair[mode]["cases"]
            assert [r["expected"] for r in rows] == labels + [None, None]
            assert [r["query"] for r in rows] == [r["query"] for r in reference]
            assert all(set(r["ranked"]) <= set(labels) and len(r["ranked"]) <= 3 for r in rows)
        if language == questions == "zh-CN":
            assert pair["han_vs_words"]["hit_at_1"] == {"gained": list(range(6)), "lost": []}
            assert pair["han_vs_words"]["empty_at_3"] == {"gained": [], "lost": [6, 7]}
        else:
            assert all(
                not indices
                for changes in pair["han_vs_words"].values()
                for indices in changes.values()
            )
        assert pair["words"]["scores"]["words"]["hit_at_1"] == int(
            language == questions and questions != "zh-CN"
        )
    with pytest.raises(SystemExit):
        probe.main(["--multilingual", "--corrections"])


def test_multilingual_semantic_fallback_is_local_to_each_pair(monkeypatch, capsys):
    from brainhouse import retrieval_probe as probe

    def encode(batch):
        if "museo" in batch[0]:
            raise RuntimeError("fixture-only")
        return [[1, len(text)] for text in batch]

    monkeypatch.setenv("BRAINHOUSE_ENCODER_DIR", "unused")
    factory = Mock(return_value=encode)
    monkeypatch.setattr(probe, "LocalEncoder", factory)
    probe.main(["--multilingual"])
    factory.assert_called_once_with("unused")
    raw = capsys.readouterr().out
    assert "fixture-only" not in raw and "unused" not in raw
    for pair in json.loads(raw)["pairs"]:
        expected_failures = 2 if pair["questions"] == "es" else 0
        assert pair["candidate"]["fallbacks"] == expected_failures
        comparison = pair["comparison"]
        assert comparison["total"] == 8 and comparison["paired"] == 8 - expected_failures
        for side in ("lexical_on_paired", "semantic_on_paired"):
            assert comparison[side]["answerable"] == 6 - expected_failures // 2
            assert comparison[side]["unanswerable"] == 2 - expected_failures // 2


def test_han_bigram_boundaries_and_mixed_scripts():
    from brainhouse.brain import _han_terms

    assert list(_han_terms("北桥，维修站 ABC007站点123 大 门")) == [
        "北桥",
        "维修",
        "修站",
        "abc007",
        "站点",
        "123",
        "大",
        "门",
    ]
    assert list(_han_terms("𠀀森林 École U\u0308ber")) == [
        "𠀀森",
        "森林",
        "école",
        "über",
    ]


@pytest.mark.parametrize("selector", ["\ufe00", "\ufe0f", "\U000e0100", "\U000e01ef"])
@pytest.mark.parametrize("fallback", [False, True])
def test_han_variant_recall(tmp_path, selector, fallback):
    home = House(tmp_path).apartment("reader")
    marked = f"北{selector}桥"
    with Agent(
        home, lexical_mode="han_bigrams", encoder=(lambda batch: []) if fallback else None
    ) as reader:
        reader.learn(marked)
        reader.learn("南门")
        for query, expected in [
            ("北桥", marked),
            (f"南{selector}门", "南门"),
            (f"西{selector}区", None),
        ]:
            hits = reader.recall(query, reinforce=False)
            assert [hit["text"] for hit in hits] == ([expected] if expected else [])


@pytest.mark.parametrize("fallback", [False, True])
def test_han_mode_reads_existing_revisions_without_rewriting_vectors(tmp_path, fallback):
    home = House(tmp_path).apartment("reader")
    with Agent(home) as writer:
        old = writer.learn("北桥星期五重新开放。")
        current = writer.correct_fact(old, "北桥星期六重新开放。")
        writer.learn("北，桥")
        writer.learn("编号014")
        original = writer.brain.db.execute("SELECT * FROM nodes ORDER BY id").fetchall()

    with Agent(
        home, lexical_mode="han_bigrams", encoder=(lambda batch: []) if fallback else None
    ) as reader:
        reader.brain.db.execute("PRAGMA query_only=ON")
        hits = reader.recall("北桥什么时候重新开放？", reinforce=False)
        assert [hit["id"] for hit in hits] == [current]
        assert hits[0]["text"] == "北桥星期六重新开放。"
        assert reader.brain.last_retrieval == (
            "han_bigrams-fallback" if fallback else "han_bigrams"
        )
        assert reader.recall("14", reinforce=False) == []
        assert reader.recall("014", reinforce=False)[0]["text"] == "编号014"
        assert reader.brain.db.execute("SELECT * FROM nodes ORDER BY id").fetchall() == original


def test_library_control_counts_both_orders_and_unsupported_questions():
    from brainhouse.retrieval_probe import _library_control

    report = _library_control()
    summary = report["summary"]
    assert (
        summary["direct"]["ranked"]
        == summary["direct"]["checked"]
        == dict(lookups=8, correct=8, abstentions=0, order_changes=0)
    )
    assert summary["paraphrase"]["ranked"] == dict(
        lookups=8, correct=4, abstentions=0, order_changes=4
    )
    assert summary["paraphrase"]["checked"] == summary["direct"]["checked"]
    assert summary["outside_template"]["ranked"]["correct"] == 4
    assert summary["outside_template"]["checked"] == dict(
        lookups=4, correct=0, abstentions=4, order_changes=0
    )
    for group, count in (("missing", 4), ("conflict", 2)):
        assert summary[group]["ranked"]["correct"] == 0
        assert summary[group]["checked"] == dict(
            lookups=count, correct=count, abstentions=count, order_changes=0
        )
    for row in report["cases"]:
        if row["group"] == "conflict":
            assert row["ranked"] == ["east_open", "alternate"]
        if row["group"] == "paraphrase":
            assert row["ranked"][0] != row["ranked"][1]
            assert row["checked"] == [row["expected"]] * 2
