"""Small synthetic recall probe. Each query starts with fresh, equal weights."""

import argparse
import json
import os
from collections import Counter
from tempfile import TemporaryDirectory
from time import perf_counter

from . import Agent, House, LocalEncoder
from .semantic import Encoder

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


def probe(
    encoder: Encoder | None = None,
    *,
    corrections: bool = False,
    lexical_floor: float = 0.0,
    queries=QUERIES,
) -> dict:
    """Report each actual backend separately so fallback cannot inflate semantic scores."""
    counts = Counter()
    cases = []
    elapsed = 0.0
    with TemporaryDirectory() as root:
        house = House(root)
        for index, (query, expected) in enumerate(queries):
            with Agent(
                house.apartment(f"case-{index}"), encoder=encoder, lexical_floor=lexical_floor
            ) as agent:
                ids = {}
                for label, text in FACTS.items():
                    if corrections and label == "update":
                        ids[label] = agent.correct_fact(ids["launch"], text)
                    else:
                        ids[label] = agent.learn(text)
                labels = {value: label for label, value in ids.items()}
                start = perf_counter()
                hits = agent.recall(query, k=3)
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
    scores = {}
    for backend in counts:
        subset = [c for c in cases if c["backend"] == backend]
        positive = [c for c in subset if c["expected"] is not None]
        negative = [c for c in subset if c["expected"] is None]
        ranks = [
            c["ranked"].index(c["expected"]) + 1
            for c in positive
            if c["expected"] in c["ranked"]
        ]
        scores[backend] = {
            "answerable": len(positive),
            "hit_at_1": ranks.count(1) / len(positive) if positive else None,
            "hit_at_3": len(ranks) / len(positive) if positive else None,
            "mrr_at_3": sum(1 / rank for rank in ranks) / len(positive) if positive else None,
            "unanswerable": len(negative),
            "empty_at_3": sum(not c["ranked"] for c in negative) / len(negative)
            if negative
            else None,
        }
    return {
        "corrections": corrections,
        "lexical_floor": lexical_floor,
        "scores": scores,
        "fallbacks": counts["lexical-fallback"],
        "recall_ms_total": round(elapsed * 1000, 2),
        "cases": cases,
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--corrections", action="store_true", help="Also test explicit fact revisions"
    )
    parser.add_argument(
        "--lexical-sweep",
        action="store_true",
        help="Compare lexical floors only, ignoring encoder settings",
    )
    args = parser.parse_args()
    if args.lexical_sweep:
        print(json.dumps(lexical_sweep(corrections=args.corrections), indent=2))
        raise SystemExit
    report = {"baseline": probe()}
    if args.corrections:
        report["baseline_corrected"] = probe(corrections=True)
    directory = os.environ.get("BRAINHOUSE_ENCODER_DIR")
    if directory:
        encoder = LocalEncoder(directory)
        report["candidate"] = probe(encoder)
        if args.corrections:
            report["candidate_corrected"] = probe(encoder, corrections=True)
    print(json.dumps(report, indent=2))
