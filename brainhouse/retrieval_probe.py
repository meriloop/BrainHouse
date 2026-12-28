"""Synthetic recall probes with fresh stores or a shared council history."""

import json
import os
import re
from collections import Counter
from contextlib import closing
from dataclasses import replace
from functools import partial
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

from . import (
    Agent,
    EvidenceUnavailable,
    House,
    LocalEncoder,
    RecallPolicy,
    StaleProposal,
    inspect_round,
    read_round_decision,
    run_council,
)
from ._cli import CommandParser, storage_errors
from .brain import Brain, _tokens
from .pilot import MissingCapacity, Reviewer, decide
from .semantic import Encoder
from .session import seed_memory

FACTS = {
    "flight": "The aircraft departs at noon.",
    "library": "Books are due back in fourteen days.",
    "garden": "Water the seedlings every morning.",
    "launch": "The old release date was Monday.",
    "update": "The release date changed from Monday to Thursday.",
    "repair": "Bicycle repairs are available at the workshop.",
}
QUERIES = (
    ("aircraft departs", "flight"),
    ("When does the plane take off?", "flight"),
    ("How long can I borrow a novel?", "library"),
    ("When should young plants be irrigated?", "garden"),
    ("What is the latest release date?", "update"),
    ("Where can I get my bike fixed?", "repair"),
    ("What is the price of coffee?", None),
    ("Who won the chess tournament?", None),
)


RELATED_MISSING = (
    ("Which gate does the aircraft depart from?", None),
    ("What is the fine for books returned late?", None),
    ("How much water do the seedlings need?", None),
    ("Who chose the old release date?", None),
    ("Why was the release date changed?", None),
    ("How much do bicycle repairs cost at the workshop?", None),
)


# Record, direct question, paraphrase, missing detail, unrelated question.
OVERLAP_CASES = (
    (
        "The observatory closes at midnight.",
        "When does the observatory close?",
        "When does stargazing end?",
        "How old is the observatory?",
        "Who painted the sunset?",
    ),
    (
        "Fresh towels are in the blue cabinet.",
        "Where are fresh towels stored?",
        "Where can I find clean linens?",
        "How many fresh towels are available?",
        "How far is the coast?",
    ),
    (
        "The north bridge reopens on Friday.",
        "When will the north bridge reopen?",
        "When can traffic cross the river again?",
        "Who designed the north bridge?",
        "Who hosts the music festival?",
    ),
    (
        "Museum entry costs eight credits.",
        "How much does museum entry cost?",
        "What is the admission fee for the gallery?",
        "What time does the museum open?",
        "When does it rain?",
    ),
    (
        "The bakery sells rye bread on Sundays.",
        "Which days does the bakery sell rye bread?",
        "When are dark loaves available?",
        "Where is the bakery?",
        "What are the rules for voting?",
    ),
    (
        "Store spare batteries in drawer six.",
        "Which drawer holds spare batteries?",
        "Where are the replacement cells kept?",
        "How long do spare batteries last?",
        "How big is the moon?",
    ),
)


def _compare_overlap(facts, queries):
    cases = []
    for query, expected in queries:
        with closing(Brain(Path(":memory:"))) as brain:
            labels = {brain.add(text, "fact"): label for label, text in facts.items()}
            hits = brain.recall(query, k=len(labels), reinforce=False)
        words = set(_tokens(query))
        filtered = [hit for hit in hits if any(w in words for w in _tokens(hit["text"]))]
        cases.append(
            {
                "query": query,
                "expected": expected,
                "baseline": [labels[h["id"]] for h in hits[:3]],
                "overlap": [labels[h["id"]] for h in filtered[:3]],
            }
        )
    summary = {}
    for key in ("baseline", "overlap"):
        summary[key] = sum(
            not case[key] if case["expected"] is None else case["expected"] in case[key]
            for case in cases
        )
    return {
        "successes": summary,
        "returned": {key: sum(len(case[key]) for case in cases) for key in summary},
        "cases": cases,
    }


def _feedback_control():
    """Replay a selected ranking reversal, using the same facts and questions in each arm."""
    facts = {"museum": OVERLAP_CASES[3][0], "batteries": OVERLAP_CASES[5][0]}
    questions = [
        QUERIES[6][0],
        QUERIES[7][0],
        RELATED_MISSING[0][0],
        RELATED_MISSING[2][0],
        OVERLAP_CASES[1][-1],
    ]
    task = "Look up costs"

    def quote(stage, prompt):
        lines = prompt.splitlines()
        if stage == "propose":
            return lines[3] if len(lines) > 3 else "No record"
        if stage == "critique":
            return "Check the quoted record."
        if stage == "revise":
            return lines[3]
        votes = set(json.loads(lines[-1]).values())
        return votes.pop() if len(votes) == 1 else "Disagreement"

    def unavailable(batch):
        raise RuntimeError("Simulated encoder outage")

    def run(mode, reinforce, *, encoder=None, reinforce_fallback=True):
        with TemporaryDirectory() as root:
            house = House(root)

            def reader(name):
                return Agent(
                    house.apartment(name),
                    respond=quote,
                    encoder=encoder,
                    lexical_mode=mode,
                    recall_kinds=("fact",),
                    recall_k=1,
                )

            with reader("first") as first, reader("second") as second:
                members = [first, second]
                labels = {
                    a.name: {a.learn(text): key for key, text in facts.items()} for a in members
                }

                def ranking():
                    return [
                        {"record": labels[first.name][hit["id"]], "score": hit["score"]}
                        for hit in first.recall(task, k=2, kinds=("fact",), reinforce=False)
                    ]

                def council(query, strengthen):
                    result = run_council(
                        query,
                        members,
                        arbitrate=quote,
                        recall_policy=RecallPolicy(
                            reinforce=strengthen, reinforce_fallback=reinforce_fallback
                        ),
                        require_current_sources=True,
                    )
                    saved = {
                        a.name: a.read_episode(result["episodes"][a.name]) for a in members
                    }
                    return {
                        "backends": {
                            name: row["proposal_backend"] for name, row in saved.items()
                        },
                        "reinforced": {
                            name: row["proposal_reinforced"] for name, row in saved.items()
                        },
                        "decision": result["synthesis"],
                        "sources": {
                            name: [labels[name][ref["id"]] for ref in row["proposal_sources"]]
                            for name, row in saved.items()
                        },
                    }

                initial = ranking()
                history = [council(question, reinforce) for question in questions]
                return {
                    "initial": initial,
                    "history": history,
                    "after": ranking(),
                    "final": council(task, False),
                }

    return {
        "facts": facts,
        "questions": questions,
        "task": task,
        "hashed": run("hashed", True),
        "frozen": run("hashed", False),
        "words": run("words", True),
        "simulated_outage": run("hashed", True, encoder=unavailable),
        "simulated_outage_guarded": run(
            "hashed", True, encoder=unavailable, reinforce_fallback=False
        ),
    }


def word_overlap() -> dict:
    """Paired top-three retrieval or empty-list counts, without running an encoder."""
    facts = {str(i): row[0] for i, row in enumerate(OVERLAP_CASES)}
    groups = {
        "original": _compare_overlap(FACTS, [q for q in QUERIES if q[1] is not None]),
        "original_missing": _compare_overlap(
            FACTS, [q for q in QUERIES + RELATED_MISSING if q[1] is None]
        ),
    }
    for column, name in enumerate(("direct", "paraphrase", "related_missing", "unrelated"), 1):
        queries = [
            (row[column], str(i) if column <= 2 else None)
            for i, row in enumerate(OVERLAP_CASES)
        ]
        groups[name] = _compare_overlap(facts, queries)
    return {
        "facts": facts,
        "original_facts": FACTS,
        "groups": groups,
        "feedback": _feedback_control(),
    }


def _outcomes(case):
    target, hits = case["expected"], case["ranked"]
    if target is None:
        return {"empty_at_3": not hits}
    rank = hits.index(target) + 1 if target in hits else None
    return {
        "hit_at_1": rank == 1,
        "hit_at_3": rank is not None,
        "mrr_at_3": 1 / rank if rank else 0,
    }


def _scores(cases):
    rows = [_outcomes(case) for case in cases]
    positive = [row for row in rows if "hit_at_1" in row]
    negative = [row for row in rows if "empty_at_3" in row]

    def mean(group, metric):
        return sum(row[metric] for row in group) / len(group) if group else None

    return {
        "answerable": len(positive),
        "hit_at_1": mean(positive, "hit_at_1"),
        "hit_at_3": mean(positive, "hit_at_3"),
        "mrr_at_3": mean(positive, "mrr_at_3"),
        "unanswerable": len(negative),
        "empty_at_3": mean(negative, "empty_at_3"),
    }


def _changes(pairs):
    """Keep original case indices, including gaps from skipped fallback queries."""
    changes = {
        metric: {"gained": [], "lost": []}
        for metric in ("hit_at_1", "hit_at_3", "mrr_at_3", "empty_at_3")
    }

    for index, left, right in pairs:
        before, after = _outcomes(left), _outcomes(right)
        for metric, value in before.items():
            if value != after[metric]:
                changes[metric]["gained" if after[metric] > value else "lost"].append(index)
    return changes


def _matched_pairs(baseline, candidate, backend):
    if baseline["corrections"] != candidate["corrections"]:
        raise ValueError("Mismatched revision settings")
    pairs = []
    for index, (left, right) in enumerate(
        zip(baseline["cases"], candidate["cases"], strict=True)
    ):
        if (left["query"], left["expected"]) != (right["query"], right["expected"]):
            raise ValueError("Mismatched retrieval cases")
        if right["backend"] == backend:
            pairs.append((index, left, right))
    return pairs


def _paired_scores(baseline, candidate):
    """Compare the same queries when a local encoder fails partway through a run."""
    pairs = _matched_pairs(baseline, candidate, "semantic")
    return {
        "total": len(candidate["cases"]),
        "paired": len(pairs),
        "changes": _changes(pairs),
        "lexical_on_paired": _scores([left for _, left, _ in pairs]),
        "semantic_on_paired": _scores([right for _, _, right in pairs]),
        "candidate_with_fallback": _scores(candidate["cases"]),
    }


def probe(
    encoder: Encoder | None = None,
    *,
    corrections: bool = False,
    lexical_floor: float = 0.0,
    lexical_mode: str = "hashed",
    queries=QUERIES,
    facts=FACTS,
) -> dict:
    """Report each actual backend separately so fallback cannot inflate semantic scores."""
    counts = Counter()
    cases = []
    elapsed = 0.0
    with TemporaryDirectory() as root:
        house = House(root)
        for index, (query, expected) in enumerate(queries):
            with Agent(
                house.apartment(f"case-{index}"),
                encoder=encoder,
                lexical_floor=lexical_floor,
                lexical_mode=lexical_mode,
            ) as agent:
                ids = {}
                for label, text in facts.items():
                    if corrections and label == "update":
                        ids[label] = agent.correct_fact(ids["launch"], text)
                    else:
                        ids[label] = agent.learn(text)
                labels = {value: label for label, value in ids.items()}
                start = perf_counter()
                hits = agent.recall(query, k=3, reinforce=False)
                elapsed += perf_counter() - start
                backend = agent.brain.last_retrieval
                counts[backend] += 1
                ranked = [labels[hit["id"]] for hit in hits]
                cases.append(
                    dict(
                        query=query,
                        expected=expected,
                        ranked=ranked,
                        backend=backend,
                        scores=[hit["score"] for hit in hits],
                    )
                )
    scores = {
        backend: _scores([case for case in cases if case["backend"] == backend])
        for backend in counts
    }
    return {
        "corrections": corrections,
        "lexical_floor": lexical_floor,
        "scores": scores,
        "fallbacks": sum(n for backend, n in counts.items() if backend.endswith("-fallback")),
        "recall_ms_total": round(elapsed * 1000, 2),
        "cases": cases,
    }


# Aligned translations. The two final questions ask for details absent in every store.
_LANGUAGES = ("en", "es", "zh-CN")
_TRANSLATIONS = (
    (
        "museum",
        (
            "Museum entry costs eight credits.",
            "La entrada al museo cuesta ocho créditos.",
            "博物馆门票为八个积分。",
        ),
        (
            "How much does museum entry cost?",
            "¿Cuánto cuesta la entrada al museo?",
            "博物馆门票多少钱？",
        ),
    ),
    (
        "bridge",
        (
            "The north bridge reopens on Friday.",
            "El puente norte reabre el viernes.",
            "北桥星期五重新开放。",
        ),
        (
            "When does the north bridge reopen?",
            "¿Cuándo reabre el puente norte?",
            "北桥什么时候重新开放？",
        ),
    ),
    (
        "towels",
        (
            "Fresh towels are in the blue cabinet.",
            "Las toallas limpias están en el armario azul.",
            "干净的毛巾放在蓝色柜子里。",
        ),
        (
            "Where are the clean towels?",
            "¿Dónde están las toallas limpias?",
            "干净的毛巾在哪里？",
        ),
    ),
    (
        "garden",
        (
            "Water the seedlings every morning.",
            "Riega las plantas jóvenes cada mañana.",
            "每天早上给幼苗浇水。",
        ),
        (
            "When should I water the seedlings?",
            "¿Cuándo debo regar las plantas jóvenes?",
            "应该什么时候给幼苗浇水？",
        ),
    ),
    (
        "bakery",
        (
            "The bakery sells rye bread on Sundays.",
            "La panadería vende pan de centeno los domingos.",
            "面包店每周日出售黑麦面包。",
        ),
        (
            "When does the bakery sell rye bread?",
            "¿Cuándo vende la panadería pan de centeno?",
            "面包店什么时候出售黑麦面包？",
        ),
    ),
    (
        "repair",
        (
            "Bicycles are repaired at the workshop.",
            "Las bicicletas se reparan en el taller.",
            "自行车在维修站修理。",
        ),
        (
            "Where can I get a bicycle repaired?",
            "¿Dónde se reparan las bicicletas?",
            "哪里可以修理自行车？",
        ),
    ),
    (
        None,
        None,
        (
            "When does the museum open?",
            "¿Cuándo abre el museo?",
            "博物馆什么时候开门？",
        ),
    ),
    (
        None,
        None,
        (
            "How much does a bicycle repair cost?",
            "¿Cuánto cuesta reparar una bicicleta?",
            "修理自行车需要多少钱？",
        ),
    ),
)


def _library_lookup(question):
    """Recognize a narrow synthetic schedule vocabulary without seeing any times."""
    match = re.fullmatch(r"(.区图书馆)(?:几点|什么时候)(开馆|闭馆|开放|关门|午休)？", question)
    if not match:
        raise EvidenceUnavailable("Unsupported library question")
    branch, field = match.groups()
    field = {"开放": "开馆", "关门": "闭馆"}.get(field, field)
    prefix = branch + field + "时间为"
    return lambda kind, text: text.startswith(prefix)


def _library_control():
    """Measure top-one stability and abstention with similar Han records."""
    facts = {
        "east_open": "东区图书馆开馆时间为08:00。",
        "east_close": "东区图书馆闭馆时间为18:00。",
        "west_open": "西区图书馆开馆时间为09:00。",
        "west_close": "西区图书馆闭馆时间为19:00。",
    }
    questions = [
        ("direct", "东区图书馆几点开馆？", "east_open"),
        ("direct", "东区图书馆几点闭馆？", "east_close"),
        ("direct", "西区图书馆几点开馆？", "west_open"),
        ("direct", "西区图书馆几点闭馆？", "west_close"),
        ("paraphrase", "东区图书馆什么时候开放？", "east_open"),
        ("paraphrase", "东区图书馆什么时候关门？", "east_close"),
        ("paraphrase", "西区图书馆什么时候开放？", "west_open"),
        ("paraphrase", "西区图书馆什么时候关门？", "west_close"),
        ("outside_template", "东区图书馆开馆时间是几点？", "east_open"),
        ("outside_template", "西区图书馆闭馆时间是几点？", "west_close"),
        ("missing", "南区图书馆几点开馆？", None),
        ("missing", "东区图书馆几点午休？", None),
    ]
    conflict = {"alternate": "东区图书馆开馆时间为10:00。"}
    cases = []
    for extra, tasks in (({}, questions), (conflict, [("conflict", questions[0][1], None)])):
        records = list((facts | extra).items())
        rows = [
            dict(group=group, query=query, expected=target, ranked=[], checked=[])
            for group, query, target in tasks
        ]
        for order in (records, records[::-1]):
            with closing(Brain(Path(":memory:"), lexical_mode="han_bigrams")) as brain:
                labels = {brain.add(text, "fact"): label for label, text in order}
                brain.db.execute("PRAGMA query_only=ON")
                for row in rows:
                    query = row["query"]
                    hits = brain.recall(query, k=1, reinforce=False)
                    row["ranked"].append(labels[hits[0]["id"]] if hits else None)
                    try:
                        (hit,) = brain.recall(
                            query,
                            k=1,
                            reinforce=False,
                            accept=_library_lookup(query),
                            require_unique=True,
                        )
                    except EvidenceUnavailable:
                        row["checked"].append(None)
                    else:
                        row["checked"].append(labels[hit["id"]])
        cases.extend(rows)
    summary = {}
    for group in dict.fromkeys(row["group"] for row in cases):
        subset = [row for row in cases if row["group"] == group]
        summary[group] = {
            mode: dict(
                lookups=2 * len(subset),
                abstentions=sum(label is None for row in subset for label in row[mode]),
                correct=sum(label == row["expected"] for row in subset for label in row[mode]),
                order_changes=sum(row[mode][0] != row[mode][1] for row in subset),
            )
            for mode in ("ranked", "checked")
        }
    return {"facts": facts, "conflict_only": conflict, "cases": cases, "summary": summary}


def multilingual_probe(encoder: Encoder | None = None):
    """Keep the same record order and target labels across language pairs."""
    stores = {
        language: {key: facts[i] for key, facts, _ in _TRANSLATIONS if facts}
        for i, language in enumerate(_LANGUAGES)
    }
    results = []
    for language, facts in stores.items():
        for index, question_language in enumerate(_LANGUAGES):
            queries = [(texts[index], key) for key, _, texts in _TRANSLATIONS]
            search = partial(probe, queries=queries, facts=facts)
            baseline = search()
            words = search(lexical_mode="words")
            han = search(lexical_mode="han_bigrams")
            row = dict(
                records=language,
                questions=question_language,
                baseline=baseline,
                words=words,
                words_changes=_changes(_matched_pairs(baseline, words, "words")),
                han_bigrams=han,
                han_vs_words=_changes(_matched_pairs(words, han, "han_bigrams")),
            )
            if encoder is not None:
                candidate = search(encoder)
                row.update(candidate=candidate, comparison=_paired_scores(baseline, candidate))
            results.append(row)
    return {"stores": stores, "pairs": results, "han_control": _library_control()}


def _route_query(task: str) -> str:
    match = re.fullmatch(r"Which shipment leaves (\w+) for (\w+)\?", task)
    if not match:
        raise ValueError("Expected the synthetic route template")
    return f"from {match[1]} to {match[2]}"


def _departure(stage: str, prompt: str) -> str:
    # The responder has no timetable. Copy only the departure from the retrieved note.
    times = re.findall(r"^Cargo .* departs at (\w+)\.$", prompt, re.MULTILINE)
    return times[0] if len(times) == 1 else "unknown"


def route_probe() -> dict:
    """Counterbalance direction, departure assignment and insertion order."""
    pairs = (
        ("port", "warehouse"),
        ("mill", "market"),
        ("depot", "station"),
        ("quarry", "factory"),
    )
    templates = {
        "direct": "When does cargo travel from {0} to {1}?",
        "destination_first": "When does cargo travel to {1} from {0}?",
        "paraphrase": "Which shipment leaves {0} for {1}?",
    }
    templates["structured"] = templates["paraphrase"]
    cases = []
    with TemporaryDirectory() as root:
        house = House(root)
        for left, right in pairs:
            for forward, backward in (("noon", "dusk"), ("dusk", "noon")):
                routes = [(left, right, forward), (right, left, backward)]
                for order in (routes, routes[::-1]):
                    home = house.apartment(f"route-{len(cases)}")
                    with Agent(home) as writer:
                        notes = {}
                        for a, b, time in order:
                            text = f"Cargo from {a} to {b} departs at {time}."
                            notes[writer.learn(text)] = text
                    for mode in ("hashed", "words"):
                        cases.extend(_route_cases(home, mode, templates, routes, notes))
    summary = {}
    for mode in ("hashed", "words"):
        summary[mode] = {}
        for name in templates:
            rows = [c for c in cases if c["mode"] == mode and c["group"] == name]
            summary[mode][name] = {
                "trials": len(rows),
                "correct": sum(c["answer"] == c["expected"] for c in rows),
                "unknown": sum(c["answer"] == "unknown" for c in rows),
            }
    return {"summary": summary, "cases": cases, "evidence": _route_evidence()}


def _checked_departure(task, notes):
    """Accept one unambiguous time for the requested direction in the visible notes."""
    route = re.escape(_route_query(task))
    times = {
        match[1]
        for note in notes
        if (match := re.fullmatch(rf"Cargo {route} departs at (\w+)\.", note))
    }
    return next(iter(times)) if len(times) == 1 else "unknown"


def _route_readers(stage, prompt):
    task, _, evidence = prompt.partition("\nMake an independent proposal.")
    notes = evidence.strip().splitlines()
    task = task.strip()
    return json.dumps(
        {
            "copy_first": _departure(stage, notes[0] if notes else ""),
            "check_first": _checked_departure(task, notes[:1]),
            "check_three": _checked_departure(task, notes),
        }
    )


def _route_evidence():
    # New locations, two directions per pair and distinct times in each schedule.
    pairs = (("orchard", "pier"), ("granary", "forge"), ("tower", "valley"), ("wharf", "farm"))
    absent = ("glade", "lodge", "lake", "tunnel", "meadow", "field", "park", "camp")
    routes = [pair for a, b in pairs for pair in ((a, b), (b, a))]
    times = ("dawn", "noon", "dusk", "midnight", "sunrise", "morning", "evening", "sunset")
    cases = []
    summary = []
    with TemporaryDirectory() as root:
        house = House(root)
        for shift in (0, 4):
            schedule = dict(zip(routes, times[shift:] + times[:shift], strict=True))
            for reverse in (False, True):
                home = house.apartment(f"schedule-{shift}-{int(reverse)}")
                with Agent(home) as writer:
                    records = {
                        writer.learn(f"Cargo from {a} to {b} departs at {schedule[a, b]}."): [
                            a,
                            b,
                            schedule[a, b],
                        ]
                        for a, b in (routes[::-1] if reverse else routes)
                    }
                for mode in ("hashed", "words"):
                    with Agent(
                        home, respond=_route_readers, recall_k=3, lexical_mode=mode
                    ) as agent:
                        agent.brain.db.execute("PRAGMA query_only=ON")
                        for i, (a, b) in enumerate(routes):
                            for group, origin, destination in (
                                ("scheduled", a, b),
                                ("unlisted_pair", a, routes[(i + 2) % len(routes)][1]),
                                ("unseen_places", absent[i], absent[(i + 1) % len(absent)]),
                            ):
                                task = f"Which shipment leaves {origin} for {destination}?"
                                hits = []
                                answers = json.loads(
                                    agent.propose(task, reinforce=False, on_recall=hits.extend)
                                )
                                prefix = f"Cargo {_route_query(task)} departs at "
                                policy = RecallPolicy(
                                    k=1, accept=lambda kind, text, p=prefix: text.startswith(p)
                                )
                                selected = []
                                filtered = json.loads(
                                    agent.propose(
                                        task,
                                        reinforce=False,
                                        on_recall=selected.extend,
                                        recall_policy=policy,
                                    )
                                )["copy_first"]
                                cases.append(
                                    {
                                        "filtered_first": filtered,
                                        "filtered_hits": [records[h["id"]] for h in selected],
                                        "mode": mode,
                                        "group": group,
                                        "task": task,
                                        "shift": shift,
                                        "reverse": reverse,
                                        "expected": schedule.get((origin, destination)),
                                        "retrieved": [records[h["id"]] for h in hits],
                                        "answers": answers,
                                    }
                                )
    for mode in ("hashed", "words"):
        for group in ("scheduled", "unlisted_pair", "unseen_places"):
            rows = [r for r in cases if r["mode"] == mode and r["group"] == group]
            result = {"mode": mode, "group": group, "trials": len(rows)}
            for reader in (*rows[0]["answers"], "filtered_first"):
                counts = {"correct": 0, "wrong": 0, "unknown": 0}
                for row in rows:
                    answer = (
                        row["filtered_first"]
                        if reader == "filtered_first"
                        else row["answers"][reader]
                    )
                    if answer == "unknown":
                        counts["unknown"] += 1
                    elif answer == row["expected"]:
                        counts["correct"] += 1
                    else:
                        counts["wrong"] += 1
                result[reader] = counts
            summary.append(result)
    return {"summary": summary, "cases": cases}


def _route_cases(home, mode, templates, routes, notes):
    with Agent(home, respond=_departure, recall_k=1, lexical_mode=mode) as agent:
        agent.brain.db.execute("PRAGMA query_only=ON")
        for name, template in templates.items():
            agent.recall_query = _route_query if name == "structured" else None
            for a, b, expected in routes:
                task = template.format(a, b)
                hits = []
                answer = agent.propose(task, reinforce=False, on_recall=hits.extend)
                yield {
                    "mode": mode,
                    "group": name,
                    "task": task,
                    "query": _route_query(task) if agent.recall_query else task,
                    "records": notes,
                    "expected": expected,
                    "answer": answer,
                    "hits": hits,
                }


def _history_questions(names):
    for left, right in combinations(names, 2):
        pair = [left, right]
        yield (
            "pair",
            f"Pilot capacity: compare the decisions for the {left} and {right} pilots.",
            pair,
        )
        yield (
            "paraphrase",
            f"What invitation counts did the {left} and {right} pilot councils recommend?",
            pair,
        )
    for name in names:
        yield (
            "mixed",
            f"Compare the current support capacity with the {name} pilot decision.",
            ["capacity", name],
        )


def _history_terms(query):
    """Extract the two search terms from the synthetic question alone."""
    pair = re.search(r"the (\w+) and (\w+) pilots?\b", query)
    if pair:
        return pair.groups()
    mixed = re.search(r"support (\w+) with the (\w+) pilot decision", query)
    if mixed:
        return mixed.groups()
    raise ValueError("Unknown history question template")


def _interleave(first, second, k):
    """Alternate unique hits, returning unused slots to the other search."""
    selected = {}
    streams = (iter(first), iter(second))
    while len(selected) < k:
        before = len(selected)
        for stream in streams:
            for key in stream:
                if key not in selected:
                    selected[key] = None
                    if len(selected) == k:
                        return list(selected)
                    break
        if len(selected) == before:
            break
    return list(selected)


def _term_search(reader, terms):
    pooled, left, right = (
        reader.recall(text, 5, reinforce=False) for text in (" ".join(terms), *terms)
    )
    hits = {hit["id"]: hit for hit in left + right}
    order = _interleave([h["id"] for h in left], [h["id"] for h in right], 5)
    return {"pooled": pooled, "interleaved": [hits[key] for key in order]}


def history_probe(*, reverse=False, lexical_mode="hashed") -> dict:
    """Check whether all required records survive a shared five-hit budget."""
    limits = {"harbor": 12, "meadow": 25, "ridge": 8, "station": 32}
    policies = {
        "default": {},
        "one_fact": {"min_facts": 1},
        "four_facts": {"min_facts": 4},
        "episodes": {"kinds": ("episode",)},
        "facts": {"kinds": ("fact",)},
    }
    ids = {}
    cases = []
    with TemporaryDirectory() as root:
        house = House(root)
        home = house.apartment("support")
        for name in reversed(limits) if reverse else limits:
            with (
                Agent(home, respond=Reviewer(), recall_kinds=("fact",)) as member,
                Agent(house.apartment(name), respond=Reviewer()) as peer,
            ):
                if not ids:
                    seed_memory(member.brain, "support", 40)
                    ids["capacity"] = member.brain.db.execute(
                        "SELECT id FROM nodes WHERE text='Pilot capacity: 40'"
                    ).fetchone()[0]
                peer.learn(f"Pilot capacity: {limits[name]}")
                task = f"Pilot capacity: how many users can we invite for the {name} pilot?"
                result = run_council(task, [member, peer], arbitrate=decide)
                ids[name] = result["episodes"]["support"]

        with Agent(home, lexical_mode=lexical_mode) as reader:
            for group, query, required in _history_questions(limits):
                ranked = {
                    policy: [
                        hit["id"] for hit in reader.recall(query, 5, reinforce=False, **options)
                    ]
                    for policy, options in policies.items()
                }
                terms = _history_terms(query)
                for policy, hits in _term_search(reader, terms).items():
                    ranked[policy] = [hit["id"] for hit in hits]
                if group == "mixed":
                    fact, episode = query.split(" with the ")
                    ranked["split"] = [
                        hit["id"]
                        for part, kind, budget in ((fact, "fact", 2), (episode, "episode", 3))
                        for hit in reader.recall(part, budget, kinds=(kind,), reinforce=False)
                    ]
                cases.append(
                    {
                        "group": group,
                        "query": query,
                        "terms": list(terms),
                        "required": [ids[key] for key in required],
                        "ranked": ranked,
                    }
                )
    summary = {}
    for group in ("pair", "paraphrase", "mixed"):
        rows = [row for row in cases if row["group"] == group]
        summary[group] = {
            "queries": len(rows),
            **{
                f"complete_at_{k}": {
                    policy: sum(
                        set(row["required"]).issubset(row["ranked"][policy][:k]) for row in rows
                    )
                    for policy in rows[0]["ranked"]
                    if k == 5 or policy != "split"
                }
                for k in (2, 5)
            },
        }
    return {
        "backend": reader.brain.last_retrieval,
        "record_ids": ids,
        "summary": summary,
        "cases": cases,
    }


def _read_decisions(stage, prompt):
    """Interpret only the public decision fields delivered by this synthetic template."""
    query, _, notes = prompt.partition("\nMake an independent proposal.")
    pair = _history_terms(query)
    counts = {name: set() for name in pair}
    for line in notes.splitlines():
        measurement = re.fullmatch(r"Pilot capacity: (\d+)", line)
        if measurement and "capacity" in counts:
            counts["capacity"].add(int(measurement[1]))
        if not line.startswith("{"):
            continue
        record = json.loads(line)
        name = re.search(r"for the (\w+) pilot", record["task"])[1]
        if name in counts:
            counts[name].add(int(re.fullmatch(r"Invite (\d+) users\.", record["synthesis"])[1]))
    if any(len(values) != 1 for values in counts.values()):
        return "unknown"
    return json.dumps([next(iter(counts[name])) for name in pair])


def _decision_cases(home, current, ids, old, retired, wording, *, compare_copies=False):
    policies = {
        "default": {},
        "four_facts": {"min_facts": 4},
        "episodes": {"kinds": ("episode",)},
    }
    if compare_copies:
        policies.update(
            latest_episode={"kinds": ("episode",), "prefer_latest_episode": True},
            latest_copy={"kinds": ("episode",), "prefer_latest_copy": True},
        )
    with Agent(home, respond=_read_decisions) as reader:
        reader.brain.db.execute("PRAGMA query_only=ON")
        for policy, options in policies.items():
            for budget in (2, 5):
                selection = RecallPolicy(k=budget, **options)
                for left, right in combinations(current, 2):
                    task = f"Pilot capacity: compare the latest decisions for the {left} and {right} pilots."
                    hits = []
                    raw = reader.propose(
                        task, on_recall=hits.extend, reinforce=False, recall_policy=selection
                    )
                    answer = None if raw == "unknown" else json.loads(raw)
                    expected = [current[left], current[right]]
                    outcome = "correct" if answer == expected else "wrong"
                    yield {
                        "wording": wording,
                        "retired": retired,
                        "policy": policy,
                        "budget": budget,
                        "query": task,
                        "ranked": [h["id"] for h in hits],
                        "required": [ids[left], ids[right]],
                        "superseded": [old[left], old[right]],
                        "expected": expected,
                        "answer": answer,
                        "outcome": "unknown" if answer is None else outcome,
                    }


def _mixed_cases(home, current, ids, old, retired, wording):
    for mode in ("hashed", "words"):
        with Agent(home, respond=_read_decisions, lexical_mode=mode) as reader:
            reader.brain.db.execute("PRAGMA query_only=ON")
            for name in (*current, "maple"):
                query = f"Compare the current support capacity with the {name} pilot decision."
                searches = {"default": reader.recall(query, 5, reinforce=False)}
                searches.update(_term_search(reader, _history_terms(query)))
                for policy, hits in searches.items():
                    raw = reader.ask(
                        "propose",
                        query,
                        "Make an independent proposal.",
                        *(h["text"] for h in hits),
                    )
                    answer = None if raw == "unknown" else json.loads(raw)
                    expected = [40, current[name]] if name in current else None
                    if expected is None:
                        outcome = "abstained" if answer is None else "unsupported"
                    elif answer is None:
                        outcome = "unknown"
                    else:
                        outcome = "correct" if answer == expected else "wrong"
                    yield {
                        "wording": wording,
                        "retired": retired,
                        "backend": mode,
                        "policy": policy,
                        "query": query,
                        "ranked": [h["id"] for h in hits],
                        "required": [ids["capacity"], ids.get(name)],
                        "superseded": old.get(name),
                        "expected": expected,
                        "answer": answer,
                        "outcome": outcome,
                    }


def _count_answer(counts, row):
    counts[row["outcome"]] += 1
    if row["expected"] is None:
        return
    both = set(row["required"]).issubset(row["ranked"])
    counts["both_current"] += both
    if row["outcome"] == "correct":
        counts["correct_with_both" if both else "correct_without_both"] += 1


def _mixed_summary(rows):
    totals = {}
    for row in rows:
        key = (row["backend"], row["retired"], row["policy"])
        counts = totals.setdefault(key, Counter())
        _count_answer(counts, row)
        if row["expected"] is not None:
            counts["both_versions"] += (
                row["required"][1] in row["ranked"] and row["superseded"] in row["ranked"]
            )
    return [
        {
            "backend": mode,
            "retired": retired,
            "policy": policy,
            **{
                label: counts[label]
                for label in (
                    "correct",
                    "wrong",
                    "unknown",
                    "abstained",
                    "unsupported",
                    "both_current",
                    "correct_with_both",
                    "correct_without_both",
                    "both_versions",
                )
            },
        }
        for (mode, retired, policy), counts in totals.items()
    ]


def _receipt_checks(house, jobs, current, retired, wording):
    """Use the coordinator's job records, never exposing round keys in the report."""
    with Agent(house.apartment("support")) as member:
        member.brain.db.execute("PRAGMA query_only=ON")
        for name, (previous, latest) in jobs.items():
            with Agent(house.apartment(name)) as peer:
                peer.brain.db.execute("PRAGMA query_only=ON")
                for lookup, (key, task) in (
                    ("latest", latest),
                    ("previous", previous),
                    ("pending", (uuid4(), latest[1])),
                ):
                    result = read_round_decision(key, [member, peer], expected_task=task)
                    if result is None:
                        outcome = "declined"
                    elif lookup == "latest" and result == f"Invite {current[name]} users.":
                        outcome = "correct"
                    else:
                        outcome = "unexpected"
                    yield {
                        "wording": wording,
                        "pilot": name,
                        "retired": retired,
                        "lookup": lookup,
                        "outcome": outcome,
                    }


def _verified_pair(member, peer, previous, latest):
    """Compare two coordinator-ordered receipts in a static synthetic store."""
    old_key, task = previous
    new_key, new_task = latest
    if task != new_task or old_key == new_key:
        return None
    agents = [member, peer]
    old = inspect_round(old_key, agents)
    participants = old["participants"]
    if not (
        old["same_task"]
        and old["same_synthesis"]
        and participants[member.name]["status"] == "current"
        and participants[peer.name]["status"] == "outdated"
    ):
        return None
    episode = member.read_episode(participants[member.name]["episode"])
    saved = json.loads(episode["text"])
    if saved["task"] != task or not saved["synthesis"].strip():
        return None
    decision = read_round_decision(new_key, agents, expected_task=task, verify_history=True)
    if decision is None:
        return None
    return saved["synthesis"], decision


def _compare_pair(pair, extract=str):
    if pair is None:
        return "unverified"
    before, after = map(extract, pair)
    if before is None or after is None:
        return "unverified"
    return "confirmed" if before == after else "changed"


def _review_updates(house, jobs):
    with Agent(house.apartment("support")) as member:
        member.brain.db.execute("PRAGMA query_only=ON")
        for name, (previous, latest) in jobs.items():
            with Agent(house.apartment(name)) as peer:
                peer.brain.db.execute("PRAGMA query_only=ON")
                yield name, _compare_pair(_verified_pair(member, peer, previous, latest))


def _directive(text):
    """Closed pilot vocabulary. Never interpret a fragment of a longer decision."""
    match = re.fullmatch(
        r"(Invite|Send invitations to|Do not invite|Do not send invitations to) ([0-9]{1,6}) users[.]",
        text,
    )
    if match:
        return match[1].startswith("Do not"), int(match[2])
    return None


def _single_number(text):
    numbers = re.findall(r"[0-9]+", text)
    return numbers[0] if len(numbers) == 1 else None


def _wording_pair(home, partner, limits, formats):
    class InterruptedSave(Exception):
        pass

    def interrupt(name, episode):
        raise InterruptedSave

    def render(pattern, stage, prompt):
        count = decide(stage, prompt).split()[1]
        return pattern.format(count)

    interrupted = uuid4()
    task = "Pilot capacity"
    keys = [uuid4(), uuid4()]
    with (
        Agent(home, respond=Reviewer(), recall_kinds=("fact",)) as member,
        Agent(partner, respond=Reviewer(), recall_kinds=("fact",)) as peer,
    ):
        member.learn("Pilot capacity: 40")
        fact = None
        for key, limit, template in zip(keys, limits, formats, strict=True):
            text = f"Pilot capacity: {limit}"
            fact = peer.learn(text) if fact is None else peer.correct_fact(fact, text)

            run_council(
                task,
                [member, peer],
                arbitrate=partial(render, template),
                round_id=key,
                require_current_sources=True,
            )
        try:
            run_council(
                task,
                [member, peer],
                arbitrate=partial(render, formats[-1]),
                round_id=interrupted,
                on_episode=interrupt,
                require_current_sources=True,
            )
        except InterruptedSave:
            pass
    with Agent(home) as member, Agent(partner) as peer:
        for agent in (member, peer):
            agent.brain.db.execute("PRAGMA query_only=ON")
        previous = (keys[0], task)
        pair = _verified_pair(member, peer, previous, (keys[1], task))
        missing = _verified_pair(member, peer, previous, (uuid4(), task))
        if (
            member.episode_for_round(interrupted) is None
            or peer.episode_for_round(interrupted) is not None
        ):
            raise RuntimeError("Expected only the first participant to have saved the round")
        incomplete = _verified_pair(member, peer, previous, (interrupted, task))
        return {"complete": pair, "missing": missing, "interrupted": incomplete}


def _wording_control():
    """Score literal and structured comparisons on the same ordered receipt pairs."""
    invite = "Invite {} users."
    variants = (
        ("repeat", invite, 12, "confirmed"),
        ("paraphrase", "Send invitations to {} users.", 12, "confirmed"),
        ("new_count", "Send invitations to {} users.", 25, "changed"),
        ("negation", "Do not invite {} users.", 12, "changed"),
        ("unseen", "Please invite {} users.", 12, "confirmed"),
        ("condition", "Invite {} users only after approval.", 12, "changed"),
    )
    readers = {"literal": str, "number": _single_number, "directive": _directive}
    cases = []
    for label, variant, limit, expected in variants:
        for reverse in (False, True):
            formats, limits = (invite, variant), (12, limit)
            if reverse:
                formats, limits = formats[::-1], limits[::-1]
            with TemporaryDirectory() as root:
                house = House(root)
                pairs = _wording_pair(
                    house.apartment("support"), house.apartment("partner"), limits, formats
                )
            for state, values in pairs.items():
                cases.append(
                    {
                        "variant": label,
                        "reverse": reverse,
                        "state": state,
                        "expected": expected if state == "complete" else "unverified",
                        "decisions": values,
                        "results": {
                            name: _compare_pair(values, extract)
                            for name, extract in readers.items()
                        },
                    }
                )
    summary = {}
    for name in readers:
        counts = Counter()
        for row in cases:
            result = row["results"][name]
            if row["state"] != "complete":
                counts["declined" if result == "unverified" else "unsupported"] += 1
            elif result == "unverified":
                counts["abstained"] += 1
            elif result == row["expected"]:
                counts["correct"] += 1
            else:
                counts["false_change" if result == "changed" else "false_confirmation"] += 1
        summary[name] = {
            key: counts[key]
            for key in (
                "correct",
                "false_change",
                "false_confirmation",
                "abstained",
                "declined",
                "unsupported",
            )
        }
    return {"summary": summary, "cases": cases}


def _decision_history(
    first, current, wording, templates, *, compare_copies=False, partial=False, reviews=None
):
    # Hold measurement retrieval constant while varying stored task text.
    def measurement_query(_):
        return "Pilot capacity"

    with TemporaryDirectory() as root:
        house = House(root)
        home = house.apartment("support")
        facts, ids = {}, {}
        jobs = {name: [] for name in current}
        with Agent(
            home, respond=Reviewer(), recall_kinds=("fact",), recall_query=measurement_query
        ) as member:
            seed_memory(member.brain, "support", 40)
            for batch, template in zip((first, current), templates, strict=True):
                for name, limit in batch.items():
                    with Agent(
                        house.apartment(name),
                        respond=Reviewer(),
                        recall_query=measurement_query,
                    ) as peer:
                        text = f"Pilot capacity: {limit}"
                        if name in facts:
                            peer.correct_fact(facts[name], text)
                        else:
                            facts[name] = peer.learn(text)
                        task = template.format(name)
                        key = uuid4()
                        jobs[name].append((key, task))
                        result = run_council(
                            task, [member, peer], arbitrate=decide, round_id=key
                        )
                        if result["synthesis"] != f"Invite {limit} users.":
                            raise RuntimeError("Unexpected council decision in history setup")
                        ids[name] = result["episodes"]["support"]
                if batch is first:
                    old = ids.copy()
            ids["capacity"] = member.brain.db.execute(
                "SELECT id FROM nodes WHERE kind='fact' AND text='Pilot capacity: 40'"
            ).fetchone()[0]
        if reviews is not None:
            reviews.update(_review_updates(house, jobs))
        for retired in (False, True):
            if retired:
                with Agent(home) as member:
                    for name, key in old.items():
                        withdraw = (
                            reviews[name] == "changed"
                            if reviews is not None
                            else not partial or first[name] != current[name]
                        )
                        if withdraw:
                            member.retire_episode(key)
            yield (
                list(
                    _decision_cases(
                        home, current, ids, old, retired, wording, compare_copies=compare_copies
                    )
                ),
                []
                if partial
                else list(_mixed_cases(home, current, ids, old, retired, wording)),
                []
                if partial
                else list(_receipt_checks(house, jobs, current, retired, wording)),
            )


_INITIAL = "Pilot capacity for the first invitation batch"
_REMAINING = "Total capacity remaining after the first invitation batch"


class _RemainingReviewer(Reviewer):
    """Use only the total and the first council's public decision in the proposal."""

    def __init__(self):
        super().__init__()
        self.proposal_calls = 0

    def __call__(self, stage, prompt):
        if stage != "propose":
            return super().__call__(stage, prompt)
        self.proposal_calls += 1
        totals = re.findall(r"^Total capacity: ([0-9]+)$", prompt, re.MULTILINE)
        votes = []
        for line in prompt.splitlines():
            if line.startswith("{"):
                record = json.loads(line)
                if record["task"] == _INITIAL:
                    votes.append(
                        int(re.fullmatch(r"Invite ([0-9]+) users[.]", record["synthesis"])[1])
                    )
        if len(totals) != 1 or len(votes) != 1:
            raise MissingCapacity("Need one total and one first batch decision")
        remaining = max(0, int(totals[0]) - votes[0])
        return super().__call__(stage, f"Pilot capacity: {remaining}")


def _batch_policy(limits):
    facts = {f"Pilot capacity: {n}" for n in limits}
    return RecallPolicy(kinds=("fact",), accept=lambda _, text: text in facts)


def _remaining_case(
    initial,
    totals,
    policy,
    corrected,
    *,
    other=None,
    alternate=None,
    pin=False,
    missing=None,
    check_history=True,
    preflight=False,
    require_episode=False,
    snapshots=None,
):
    first, second = uuid4(), uuid4()
    with TemporaryDirectory() as root:
        house = House(root)
        support, servers = (house.apartment(name) for name in ("support", "servers"))
        with Agent(support, respond=Reviewer()) as a, Agent(servers, respond=Reviewer()) as b:
            a.learn(f"Pilot capacity: {initial[0]}")
            source = b.learn(f"Pilot capacity: {initial[1]}")
            history = [first]
            if other is None:
                prior = run_council(_INITIAL, [a, b], arbitrate=decide, round_id=first)
            else:
                # Two independent votes with the same public task. Select the
                # inputs for each vote without changing or retiring either set.
                extra = uuid4()
                history.append(extra)
                for agent, limit in zip((a, b), alternate, strict=True):
                    agent.learn(f"Pilot capacity: {limit}")
                order = [(first, _batch_policy(initial)), (extra, _batch_policy(alternate))]
                if other == "before":
                    order.reverse()
                for key, selection in order:
                    result = run_council(
                        _INITIAL,
                        [a, b],
                        arbitrate=decide,
                        round_id=key,
                        recall_policy=selection,
                    )
                    if key == first:
                        prior = result
                    elif result["synthesis"] != f"Invite {min(alternate)} users.":
                        raise RuntimeError("Unexpected independent vote")
            if missing is not None:
                # Simulate mismatched local receipts in a disposable house.
                # Keep every node and its text, energy, references and links.
                db = {a.name: a, b.name: b}[missing].brain.db
                with db:
                    updated = db.execute(
                        "UPDATE council_rounds SET round_id=? WHERE round_id=?",
                        (uuid4().bytes, first.bytes),
                    )
                    if updated.rowcount != 1:
                        raise RuntimeError("Expected one original receipt")
            if pin:
                policy = replace(policy, episode_round=first, require_episode=require_episode)
        with (
            Agent(support, respond=_RemainingReviewer()) as a,
            Agent(servers, respond=_RemainingReviewer()) as b,
        ):
            if corrected:
                b.correct_fact(source, "Pilot capacity: 1")
            members = [a, b]
            required = {
                agent.name: {
                    agent.learn(f"Total capacity: {limit}"),
                    prior["episodes"][agent.name],
                }
                for agent, limit in zip(members, totals, strict=True)
            }
            if snapshots is not None:
                snapshots.append(tuple(_vote_snapshot(agent) for agent in members))
            events = []
            try:
                if preflight:
                    with Agent(support) as left, Agent(servers) as right:
                        for reader in (left, right):
                            reader.brain.db.execute("PRAGMA query_only=ON")
                        if (
                            read_round_decision(
                                first,
                                [left, right],
                                expected_task=_INITIAL,
                                verify_history=True,
                            )
                            is None
                        ):
                            raise StaleProposal("Cannot verify first batch")
                result = run_council(
                    _REMAINING,
                    members,
                    arbitrate=decide,
                    round_id=second,
                    recall_policy=policy,
                    require_current_sources=True,
                    history_rosters={key: members for key in history}
                    if check_history
                    else None,
                    observe=events.append,
                )
            except (MissingCapacity, StaleProposal, EvidenceUnavailable) as exc:
                if any(agent.episode_for_round(second) is not None for agent in members):
                    raise RuntimeError("Incomplete evidence produced a saved decision") from exc
                answer = None
                outcome = "stale" if isinstance(exc, StaleProposal) else "missing"
            else:
                answer = int(result["synthesis"].split()[1])
                outcome = "answered"
            proposal_calls = sum(agent.respond.proposal_calls for agent in members)
            recalls = {
                e["agent"]: {hit["id"] for hit in e["hits"]}
                for e in events
                if e["stage"] == "recall"
            }
            both = all(ids <= recalls.get(name, set()) for name, ids in required.items())
        with Agent(support) as a, Agent(servers) as b:
            for agent in (a, b):
                agent.brain.db.execute("PRAGMA query_only=ON")
            verified = read_round_decision(
                second, [a, b], expected_task=_REMAINING, verify_history=True
            )
        expected = (
            None if corrected or missing is not None else max(0, min(totals) - min(initial))
        )
        return {
            "initial": initial,
            "totals": totals,
            "corrected": corrected,
            "other_vote": other,
            "missing": missing,
            "proposal_calls": proposal_calls,
            "alternate": alternate,
            "expected": expected,
            "answer": answer,
            "outcome": outcome,
            "both_sources": both,
            "verified": verified is not None and verified == f"Invite {answer} users.",
            "published": sum(e["stage"] == "propose" for e in events),
        }


def _remaining_capacity():
    policies = {
        "facts": RecallPolicy(k=2, kinds=("fact",)),
        "episodes": RecallPolicy(k=2, kinds=("episode",)),
        "mixed": RecallPolicy(k=2),
        "filtered": RecallPolicy(
            k=2,
            accept=lambda kind, text: kind == "episode" or text.startswith("Total capacity: "),
        ),
    }
    report = {}
    for name, policy in policies.items():
        rows = [
            _remaining_case(initial, totals, policy, corrected)
            for initial in ((12, 4), (4, 12), (12, 9), (12, 0))
            for totals in ((8, 20), (20, 15))
            for corrected in (False, True)
        ]
        report[name] = {
            "verified_correct": sum(
                row["verified"] and row["both_sources"] and row["answer"] == row["expected"]
                for row in rows
                if not row["corrected"]
            ),
            "unsupported": sum(row["answer"] is not None for row in rows if row["corrected"]),
            "cases": rows,
        }
    return report


def _repeated_task_votes():
    """Compare ranking with a trusted coordinator key at equal proposal depth."""
    report = {}
    for name in ("ranked", "recent", "keyed"):
        policy = RecallPolicy(
            k=2,
            min_facts=1,
            prefer_latest_episode=name == "recent",
            accept=lambda kind, text: kind == "episode" or text.startswith("Total capacity: "),
        )
        cases = [
            _remaining_case(
                initial,
                (20, 15),
                policy,
                corrected,
                other=other,
                alternate=alternate,
                pin=name == "keyed",
            )
            for left, right in (((12, 4), (9, 8)), ((4, 12), (8, 9)))
            for initial, alternate in ((left, right), (right, left))
            for other in ("before", "after")
            for corrected in (False, True)
        ]
        report[name] = {
            "verified_correct": sum(
                r["verified"] and r["both_sources"] and r["answer"] == r["expected"]
                for r in cases
                if not r["corrected"]
            ),
            "wrong_round": sum(
                r["verified"] and not r["both_sources"] for r in cases if not r["corrected"]
            ),
            "unsupported": sum(r["answer"] is not None for r in cases if r["corrected"]),
            "cases": cases,
        }
    return report


def _vote_snapshot(agent):
    """Compare pre-query memory, excluding timestamps and the varied round keys."""
    db = agent.brain.db
    return (
        db.execute("SELECT id,kind,text,vec,energy,meta FROM nodes ORDER BY id").fetchall(),
        db.execute("SELECT src,dst,confidence,shadow FROM edges ORDER BY src,dst").fetchall(),
        db.execute("SELECT episode_id FROM council_rounds ORDER BY episode_id").fetchall(),
    )


def _incomplete_votes():
    """One missing team receipt, with the same stored material in every arm."""
    policy = RecallPolicy(
        k=2,
        min_facts=1,
        accept=lambda kind, text: kind == "episode" or text.startswith("Total capacity: "),
    )
    groups = {
        "ranked": [],
        "keyed_local": [],
        "keyed_roster": [],
        "required": [],
        "preflight": [],
    }
    for initial, alternate in (((12, 4), (9, 8)), ((9, 8), (12, 4))):
        for other in ("before", "after"):
            snapshots = []
            for name, rows in groups.items():
                for missing in (None, "support", "servers"):
                    rows.append(
                        _remaining_case(
                            initial,
                            (20, 15),
                            policy,
                            False,
                            other=other,
                            alternate=alternate,
                            pin=name != "ranked",
                            missing=missing,
                            check_history=name != "keyed_local",
                            preflight=name == "preflight",
                            require_episode=name == "required",
                            snapshots=snapshots,
                        )
                    )
            if any(snapshot != snapshots[0] for snapshot in snapshots[1:]):
                raise RuntimeError("Memory differs between receipt controls")
    results = {}
    for name, rows in groups.items():
        complete = [row for row in rows if row["missing"] is None]
        partial = [row for row in rows if row["missing"] is not None]
        results[name] = {
            "complete": len(complete),
            "verified_correct": sum(
                r["verified"] and r["both_sources"] and r["answer"] == r["expected"]
                for r in complete
            ),
            "incomplete": len(partial),
            "abstained": sum(r["answer"] is None for r in partial),
            "unsupported": sum(r["answer"] is not None for r in partial),
            "proposal_calls_on_incomplete": sum(r["proposal_calls"] for r in partial),
            "published_on_incomplete": sum(r["published"] for r in partial),
            "cases": rows,
        }
    return results


def history_answers() -> dict:
    """Ask for two decisions or one measurement and a decision across revisions."""
    limits = {"harbor": 12, "meadow": 25, "ridge": 8, "station": 32}
    swapped = dict(zip(limits, reversed(limits.values()), strict=True))
    direct = "Pilot capacity: how many users can we invite for the {} pilot?"
    alternate = "Review the invitation count for the {} pilot."
    templates = {
        "same": (direct, direct),
        "direct_first": (direct, alternate),
        "direct_last": (alternate, direct),
    }
    cases, mixed, receipts = [], [], []
    for wording, pair in templates.items():
        for direction, (first, current) in enumerate(((limits, swapped), (swapped, limits))):
            for decisions, measurements, checks in _decision_history(
                first, current, wording, pair
            ):
                receipts.extend(dict(row, reverse=bool(direction)) for row in checks)
                mixed.extend(measurements)
                cases.extend(decisions)
    report = _history_results(cases, mixed, receipts)
    # A new round can confirm exactly the old numbers. Keep its results
    # separate so it cannot inflate performance on actual changes.
    stable, measurements, checks = [], [], []
    for decisions, mixed_rows, receipt_rows in _decision_history(
        limits, limits.copy(), "same", templates["same"], compare_copies=True
    ):
        stable.extend(decisions)
        measurements.extend(mixed_rows)
        checks.extend(receipt_rows)
    return {
        "model_requests": 0,
        "templates": templates,
        **report,
        "unchanged": _history_results(stable, measurements, checks),
        "partial": _partial_updates(limits, templates["same"]),
        "reviewed": _partial_updates(limits, templates["same"], review=True),
        "wording_control": _wording_control(),
        "remaining": _remaining_capacity(),
        "repeated_task": _repeated_task_votes(),
        "incomplete_votes": _incomplete_votes(),
    }


def _partial_updates(limits, templates, *, review=False):
    """Balance the changed topics across all positions in the insertion order."""
    cases, checks = [], []
    for left, right in combinations(limits, 2):
        current = limits.copy()
        current[left], current[right] = limits[right], limits[left]
        reviews = {} if review else None
        for rows, _, _ in _decision_history(
            limits,
            current,
            "same",
            templates,
            compare_copies=True,
            partial=True,
            reviews=reviews,
        ):
            for row in rows:
                terms = _history_terms(row["query"])
                row["swapped"] = [left, right]
                row["changes"] = len(set(terms) & {left, right})
                cases.append(row)
        if review:
            checks.extend(
                {"swapped": [left, right], "pilot": name, "result": result}
                for name, result in reviews.items()
            )
    return {
        "retirement_scope": "verified_text_changes" if review else "changed_topics_only",
        **({"reviews": checks} if review else {}),
        "summary": _decision_summary(cases, "changes"),
        "cases": cases,
    }


def _decision_summary(cases, group_by):
    groups = {}
    for row in cases:
        key = (row[group_by], row["retired"], row["policy"], row["budget"])
        groups.setdefault(key, []).append(row)
    summary = []
    for (group, retired, policy, budget), rows in groups.items():
        totals = Counter()
        for row in rows:
            _count_answer(totals, row)
        summary.append(
            {
                group_by: group,
                "retired": retired,
                "policy": policy,
                "budget": budget,
                "questions": len(rows),
                "both_current": totals["both_current"],
                "correct_with_both": totals["correct_with_both"],
                "correct_without_both": totals["correct_without_both"],
                **{key: totals[key] for key in ("correct", "wrong", "unknown")},
            }
        )
    return summary


def _history_results(cases, mixed, receipts):
    return {
        "summary": _decision_summary(cases, "wording"),
        "cases": cases,
        "mixed": {"summary": _mixed_summary(mixed), "cases": mixed},
        "receipts": {
            "summary": {
                lookup: dict(Counter(r["outcome"] for r in receipts if r["lookup"] == lookup))
                for lookup in ("latest", "previous", "pending")
            },
            "cases": receipts,
        },
    }


def lexical_sweep(*, corrections: bool = False) -> list[dict]:
    """Compare fresh searches, separating unrelated and same-topic missing answers."""
    return [
        {
            "floor": floor,
            "original": probe(lexical_floor=floor, corrections=corrections),
            "related_missing": probe(
                queries=RELATED_MISSING, lexical_floor=floor, corrections=corrections
            ),
        }
        for floor in (0.0, 0.10, 0.15, 0.30)
    ]


def main(argv=None):
    parser = CommandParser("brainhouse.retrieval_probe", __doc__)
    parser.add_argument(
        "--multilingual",
        action="store_true",
        help="Compare three record and question languages. Add --words to ignore encoder settings",
    )
    parser.add_argument(
        "--related-missing",
        action="store_true",
        help="Use six familiar topics with missing details instead of the original queries",
    )
    parser.add_argument(
        "--corrections", action="store_true", help="Also test explicit fact revisions"
    )
    parser.add_argument(
        "--lexical-sweep",
        action="store_true",
        help="Compare lexical floors only, ignoring encoder settings",
    )
    parser.add_argument(
        "--word-overlap",
        action="store_true",
        help="Compare lexical results with and without a shared-word requirement",
    )
    parser.add_argument(
        "--history",
        action="store_true",
        help="Test multi-record retrieval from saved councils offline",
    )
    parser.add_argument(
        "--words",
        action="store_true",
        help="Test word frequencies offline, optionally with --history",
    )
    parser.add_argument(
        "--routes", action="store_true", help="Test opposite directions offline"
    )
    parser.add_argument(
        "--history-answers",
        action="store_true",
        help="Answer paired and mixed questions after council updates offline",
    )
    args = parser.parse_args(argv)
    if args.multilingual:
        if any(
            value for name, value in vars(args).items() if name not in ("multilingual", "words")
        ):
            parser.diagnostic("Use --multilingual alone or with --words")
        directory = None if args.words else os.environ.get("BRAINHOUSE_ENCODER_DIR")
        print(
            json.dumps(
                multilingual_probe(LocalEncoder(directory) if directory else None), indent=2
            )
        )
        return
    if args.related_missing and (
        args.lexical_sweep
        or args.word_overlap
        or args.history
        or args.routes
        or args.history_answers
    ):
        parser.diagnostic("Use --related-missing alone or with --words or --corrections")
    if args.history_answers:
        if any(value for name, value in vars(args).items() if name != "history_answers"):
            parser.diagnostic("Run --history-answers on its own")
        print(json.dumps(history_answers(), indent=2))
        return
    if args.routes:
        if (
            args.words
            or args.history
            or args.corrections
            or args.lexical_sweep
            or args.word_overlap
        ):
            parser.diagnostic("Run --routes as a standalone comparison")
        print(json.dumps(route_probe(), indent=2))
        return
    if args.words and (args.lexical_sweep or args.word_overlap):
        parser.diagnostic("--words cannot be combined with --lexical-sweep or --word-overlap")
    if args.history:
        if args.corrections or args.lexical_sweep or args.word_overlap:
            parser.diagnostic("Run --history as a standalone comparison")
        print(
            json.dumps(
                history_probe(lexical_mode="words" if args.words else "hashed"), indent=2
            )
        )
        return
    if args.word_overlap:
        if args.corrections or args.lexical_sweep:
            parser.diagnostic("Run --word-overlap as a standalone comparison")
        print(json.dumps(word_overlap(), indent=2))
        return
    if args.lexical_sweep:
        print(json.dumps(lexical_sweep(corrections=args.corrections), indent=2))
        return
    search = partial(probe, queries=RELATED_MISSING if args.related_missing else QUERIES)
    report = {"baseline": search()}
    if args.corrections:
        report["baseline_corrected"] = search(corrections=True)
    if args.words:
        report["words"] = search(lexical_mode="words")
        if args.corrections:
            report["words_corrected"] = search(lexical_mode="words", corrections=True)
        for suffix in ("", "_corrected") if args.corrections else ("",):
            pairs = _matched_pairs(
                report["baseline" + suffix], report["words" + suffix], "words"
            )
            report["words_changes" + suffix] = _changes(pairs)
        print(json.dumps(report, indent=2))
        return
    directory = os.environ.get("BRAINHOUSE_ENCODER_DIR")
    if directory:
        encoder = LocalEncoder(directory)
        report["candidate"] = search(encoder)
        report["comparison"] = _paired_scores(report["baseline"], report["candidate"])
        if args.corrections:
            report["candidate_corrected"] = search(encoder, corrections=True)
            report["comparison_corrected"] = _paired_scores(
                report["baseline_corrected"], report["candidate_corrected"]
            )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    with storage_errors():
        main()
