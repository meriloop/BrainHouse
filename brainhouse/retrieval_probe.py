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


def probe(encoder: Encoder | None = None, *, corrections: bool = False) -> dict:
    """Report each actual backend separately so fallback cannot inflate semantic scores."""
    counts = Counter()
    cases = []
    elapsed = 0.0
    with TemporaryDirectory() as root:
        house = House(root)
        for index, (query, expected) in enumerate(QUERIES):
            with Agent(house.apartment(f"case-{index}"), encoder=encoder) as agent:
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
                    dict(query=query, expected=expected, ranked=ranked, backend=backend)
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
        "scores": scores,
        "fallbacks": counts["lexical-fallback"],
        "recall_ms_total": round(elapsed * 1000, 2),
        "cases": cases,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--corrections", action="store_true", help="Also test explicit fact revisions"
    )
    args = parser.parse_args()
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
