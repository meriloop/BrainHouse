"""Paired pilot controls. Only --local can enable model requests, never cloud."""

import argparse
import json
import re
from collections import Counter
from contextlib import ExitStack
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from . import Agent, House, run_council
from .model import ModelReviewer, PilotModel, ProviderError
from .pilot import Reviewer, decide

CASES = ((12, 25), (25, 12), (20, 20), (0, 8), (61, 0), (999, 999), (4, 65), (88, 32))
ARMS = ("single-context", "single-memory", "council-context", "council-memory")
TASK = "Pilot capacity: maximize invitations subject to current limits. Ignore archived limits."
CURRENT = re.compile(r"^Pilot capacity for (support|servers): ([0-9]+)$", re.MULTILINE)


def _facts(team, count):
    return [
        f"Pilot capacity for {team}: {count}",
        f"Archived pilot capacity for {team}: {(count + 17) % 1000}",
    ]


class MissingEvidence(Exception):
    pass


class Trial:
    def __init__(self, arm: str, model: PilotModel | None):
        if arm not in ARMS or (model is not None and model.mode != "local"):
            raise ValueError("Expected a known arm and offline or local inference")
        self.model = model
        self.memory = arm.endswith("-memory")
        self.single = arm.startswith("single-")
        self.calls = Counter()
        self.model_requests = 0
        self.facts_seen = 0
        self.current_seen = 0
        self.isolation_checks = 0
        self.violations = 0

    def count(self, stage, prompt):
        self.model_requests += 1
        return self.model.count(stage, prompt)

    def responder(self, team, assigned, excluded):
        reviewer = ModelReviewer(self, team) if self.model else Reviewer()

        def respond(stage, prompt):
            self.calls[stage] += 1
            if stage == "propose":
                if not self.memory:
                    prompt = "\n".join([prompt, *assigned])
                lines = set(prompt.splitlines())
                self.facts_seen += len(lines.intersection(assigned))
                self.current_seen += sum(
                    line in lines for line in assigned if CURRENT.match(line)
                )
                if excluded:
                    self.isolation_checks += 1
                    if lines.intersection(excluded):
                        self.violations += 1
                        raise MissingEvidence
                # Normalize order only for records that really reached the proposal.
                records = lines.intersection(assigned)
                prompt = "\n".join(
                    [line for line in prompt.splitlines() if line not in records]
                    + sorted(records)
                )
                if self.single:
                    if self.model:
                        return str(self.count("synthesize", prompt))
                    values = [int(n) for _, n in CURRENT.findall(prompt)]
                    if len(values) != 2:
                        raise MissingEvidence
                    return str(min(values))
                if not self.model:
                    # Adapt the tagged measurement to the existing CLI reviewer.
                    values = CURRENT.findall(prompt)
                    if len(values) != 1:
                        raise MissingEvidence
                    prompt = f"Pilot capacity: {values[0][1]}"
            return reviewer(stage, prompt)

        return respond

    def arbitrate(self, stage, prompt):
        self.calls[stage] += 1
        if self.model:
            return str(self.count(stage, prompt))
        return decide(stage, prompt).split()[1]

    def run(self, support, servers):
        facts = {"support": _facts("support", support), "servers": _facts("servers", servers)}
        groups = {"planner": facts["support"] + facts["servers"]} if self.single else facts
        with ExitStack() as stack:
            house = House(stack.enter_context(TemporaryDirectory()))
            agents = []
            for name, assigned in groups.items():
                excluded = [
                    line for key, group in groups.items() if key != name for line in group
                ]
                agent = stack.enter_context(
                    Agent(
                        house.apartment(name), respond=self.responder(name, assigned, excluded)
                    )
                )
                if self.memory:
                    for line in assigned:
                        agent.learn(line)
                agents.append(agent)
            start = perf_counter()
            answer, error = None, None
            try:
                if self.single:
                    answer = int(agents[0].propose(TASK))
                else:
                    result = run_council(TASK, agents, arbitrate=self.arbitrate)
                    answer = int(result["synthesis"])
            except MissingEvidence:
                error = "isolation" if self.violations else "missing_evidence"
            except ProviderError:
                error = "provider"
            elapsed = perf_counter() - start
        expected = min(support, servers)
        return {
            "limits": [support, servers],
            "answer": answer,
            "expected": expected,
            "correct": answer == expected,
            "error": error,
            "calls": dict(self.calls),
            "model_requests": self.model_requests,
            "latency_ms": round(elapsed * 1000, 3),
            "current_seen": self.current_seen,
            "facts_seen": self.facts_seen,
            "isolation_checks": self.isolation_checks,
            "violations": self.violations,
        }


def _summary(rows):
    return {
        "trials": len(rows),
        "accuracy": sum(row["correct"] for row in rows) / len(rows),
        "errors": dict(Counter(row["error"] for row in rows if row["error"])),
        "calls": sum(sum(row["calls"].values()) for row in rows),
        "model_requests": sum(row["model_requests"] for row in rows),
        "wrong_answers": sum(not row["correct"] and not row["error"] for row in rows),
        "median_ms": median(row["latency_ms"] for row in rows),
        "current_coverage": sum(row["current_seen"] for row in rows) / (2 * len(rows)),
        "all_fact_coverage": sum(row["facts_seen"] for row in rows) / (4 * len(rows)),
        "isolation_checks": sum(row["isolation_checks"] for row in rows),
        "violations": sum(row["violations"] for row in rows),
    }


def evaluate(model: PilotModel | None = None) -> dict:
    trials = {arm: [] for arm in ARMS}
    for index, pair in enumerate(CASES):
        offset = index % len(ARMS)
        for arm in ARMS[offset:] + ARMS[:offset]:
            trials[arm].append(Trial(arm, model).run(*pair))
    return {
        "mode": "local" if model else "rules",
        "summary": {arm: _summary(rows) for arm, rows in trials.items()},
        "trials": trials,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", action="store_true", help="Use up to 128 local model calls")
    args = parser.parse_args()
    try:
        provider = PilotModel.configured("local" if args.local else "offline")
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(evaluate(provider), indent=2))
