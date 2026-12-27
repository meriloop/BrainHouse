"""Paired pilot controls. Only --local can enable model requests, never cloud."""

import argparse
import json
import re
from collections import Counter
from contextlib import ExitStack, closing
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from . import Agent, House, run_council
from .brain import Brain
from .model import ModelReviewer, PilotModel, ProviderError, decision_prompt, parse_wire_json
from .pilot import Reviewer, decide
from .session import TASK as STUDIO_TASK, RecordedModel, seed_memory, session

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


@dataclass
class _RecordedModel:
    model: PilotModel
    actor: str
    trace: list

    def count(self, stage, prompt):
        entry = {"actor": self.actor, "stage": stage, "count": None, "error": None}
        start = perf_counter()
        try:
            entry["count"] = self.model.count(stage, prompt)
            return entry["count"]
        except ProviderError as exc:
            entry["error"] = exc.reason
            raise
        finally:
            entry["latency_ms"] = round((perf_counter() - start) * 1000, 3)
            self.trace.append(entry)


class Trial:
    def __init__(self, arm: str, model: PilotModel | None, *, revisions_only=False):
        if arm not in ARMS or (model is not None and model.mode != "local"):
            raise ValueError("Expected a known arm and offline or local inference")
        self.model = model
        self.revisions_only = revisions_only
        self.memory = arm.endswith("-memory")
        self.single = arm.startswith("single-")

    def responder(self, team, assigned, excluded):
        model = _RecordedModel(self.model, team, self.trace) if self.model else None
        reviewer = ModelReviewer(model, team) if model else Reviewer()

        def respond(stage, prompt):
            self.calls[stage] += 1
            if stage == "propose":
                if not self.memory:
                    prompt = "\n".join([prompt, *assigned])
                lines = set(prompt.splitlines())
                records = lines.intersection(assigned)
                self.facts_seen += len(records)
                for line in assigned:
                    if match := CURRENT.match(line):
                        self.limit_status[match[1]] = (
                            "present" if line in records else "missing"
                        )
                if excluded:
                    self.isolation_checks += 1
                    if lines.intersection(excluded):
                        self.violations += 1
                        raise MissingEvidence
                # Normalize order only for records that really reached the proposal.
                prompt = "\n".join(
                    [line for line in prompt.splitlines() if line not in records]
                    + sorted(records)
                )
                if self.single:
                    if model:
                        return str(model.count("synthesize", prompt))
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
            reply = reviewer(stage, prompt)
            if model and stage == "propose" and reviewer.measurement is not None:
                self.measurements[team] = reviewer.measurement
            if stage in self.positions:
                # Preserve the public count before arbitration, even if a later call fails.
                count = self.trace[-1]["count"] if model else int(reply.removeprefix("cap="))
                self.positions[stage][team] = count
            return reply

        return respond

    def arbitrate(self, stage, prompt):
        self.calls[stage] += 1
        if self.model:
            if not self.revisions_only:
                prompt = decision_prompt(prompt, self.measurements)
                self.arbiter_measurements = self.measurements.copy()
            else:
                self.arbiter_measurements = {}
            return str(_RecordedModel(self.model, "arbiter", self.trace).count(stage, prompt))
        return decide(stage, prompt).split()[1]

    def run(self, support, servers):
        self.calls = Counter()
        self.measurements = {}
        self.arbiter_measurements = None
        self.trace = []
        self.positions = {"propose": {}, "revise": {}}
        self.facts_seen = 0
        self.limit_status = {"support": "skipped", "servers": "skipped"}
        self.isolation_checks = 0
        self.violations = 0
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
        current_seen = sum(status == "present" for status in self.limit_status.values())
        limits = {"support": support, "servers": servers}
        for entry in self.trace:
            if entry["stage"] == "propose" and entry["count"] is not None:
                entry["proposal_delta"] = entry["count"] - limits[entry["actor"]]
        return {
            "limits": [support, servers],
            "answer": answer,
            "expected": expected,
            "correct": answer == expected,
            "both_limits_seen": current_seen == 2,
            "capacity_delta": None if answer is None else answer - expected,
            "error": error,
            "calls": dict(self.calls),
            "model_requests": len(self.trace),
            "model_trace": self.trace,
            "positions": None if self.single else self.positions,
            "arbiter_measurements": self.arbiter_measurements,
            "latency_ms": round(elapsed * 1000, 3),
            "limit_status": self.limit_status,
            "current_seen": current_seen,
            "facts_seen": self.facts_seen,
            "isolation_checks": self.isolation_checks,
            "violations": self.violations,
        }


def _council_comparison(rows):
    """Compare two aggregation rules on the same completed decisions."""
    if rows[0]["positions"] is None:
        return None
    pairs = Counter()
    revisions = Counter()
    for row in rows:
        proposals = row["positions"]["propose"]
        revised = row["positions"]["revise"]
        if len(revised) == 2:
            if revised["support"] != revised["servers"]:
                revisions["disagree"] += 1
            elif revised["support"] == row["expected"]:
                revisions["agree_correct"] += 1
            else:
                revisions["agree_wrong"] += 1
        if len(proposals) == 2 and row["answer"] is not None:
            initial = min(proposals.values()) == row["expected"]
            final = row["correct"]
            pairs[initial, final] += 1
    return {
        "paired_decisions": pairs.total(),
        "both_correct": pairs[True, True],
        "only_proposal_min_correct": pairs[True, False],
        "only_decision_correct": pairs[False, True],
        "neither_correct": pairs[False, False],
        "revision_pairs": revisions.total(),
        "agree_correct": revisions["agree_correct"],
        "agree_wrong": revisions["agree_wrong"],
        "disagree": revisions["disagree"],
    }


def _summary(rows):
    statuses = Counter(status for row in rows for status in row["limit_status"].values())
    stages = {}
    for row in rows:
        for entry in row["model_trace"]:
            stages.setdefault(entry["stage"], []).append(entry)
    correct_with_both = sum(row["correct"] and row["both_limits_seen"] for row in rows)
    deltas = [row["capacity_delta"] for row in rows if row["capacity_delta"] is not None]
    return {
        "trials": len(rows),
        "council_comparison": _council_comparison(rows),
        "accuracy": sum(row["correct"] for row in rows) / len(rows),
        "joint_accuracy": correct_with_both / len(rows),
        "correct_without_both_limits": sum(
            row["correct"] and not row["both_limits_seen"] for row in rows
        ),
        "over_capacity": sum(delta > 0 for delta in deltas),
        "under_capacity": sum(delta < 0 for delta in deltas),
        "errors": dict(Counter(row["error"] for row in rows if row["error"])),
        "calls": sum(sum(row["calls"].values()) for row in rows),
        "model_requests": sum(row["model_requests"] for row in rows),
        "model_stages": {
            stage: {
                "requests": len(entries),
                "failures": sum(e["error"] is not None for e in entries),
                "median_ms": median(e["latency_ms"] for e in entries),
            }
            for stage, entries in stages.items()
        },
        "wrong_answers": sum(not row["correct"] and not row["error"] for row in rows),
        "median_ms": median(row["latency_ms"] for row in rows),
        "current_coverage": statuses["present"] / (2 * len(rows)),
        "missing_limits": statuses["missing"],
        "skipped_limits": statuses["skipped"],
        "all_fact_coverage": sum(row["facts_seen"] for row in rows) / (4 * len(rows)),
        "isolation_checks": sum(row["isolation_checks"] for row in rows),
        "violations": sum(row["violations"] for row in rows),
    }


def evaluate(model: PilotModel | None = None, *, revisions_only=False) -> dict:
    trials = {arm: [] for arm in ARMS}
    for index, pair in enumerate(CASES):
        offset = index % len(ARMS)
        for arm in ARMS[offset:] + ARMS[:offset]:
            trials[arm].append(Trial(arm, model, revisions_only=revisions_only).run(*pair))
    return {
        "mode": "local" if model else "rules",
        "model_arbitration": ("revisions_only" if revisions_only else "with_measurements")
        if model
        else None,
        "summary": {arm: _summary(rows) for arm, rows in trials.items()},
        "trials": trials,
    }


def _same_recording(actual, expected):
    # Browser exports serialize whole-valued floats as integers. Booleans must
    # never stand in for a number, even though Python compares True equal to 1.
    if isinstance(expected, dict):
        return (
            isinstance(actual, dict)
            and actual.keys() == expected.keys()
            and all(_same_recording(actual[k], v) for k, v in expected.items())
        )
    if isinstance(expected, list):
        return (
            isinstance(actual, list)
            and len(actual) == len(expected)
            and all(_same_recording(a, b) for a, b in zip(actual, expected, strict=True))
        )
    if type(expected) in (float, int):
        return type(actual) in (float, int) and actual == expected
    return type(actual) is type(expected) and actual == expected


def _reconstruct(path: Path):
    # Only bounded integers from the file enter reconstruction. No provider
    # calls are possible until every field matches the regenerated session.
    try:
        with path.open("rb") as source:
            data = source.read(262145)
        if len(data) > 262144:
            raise ValueError
        log = parse_wire_json(data)
        if not isinstance(log, list) or len(log) != 11:
            raise ValueError
        limits = log[0]["limits"]
        support, servers = limits["support"], limits["servers"]
        counts = []
        for index in (2, 4, 5, 6, 7, 8, 9):
            match = re.search(r" ([0-9]{1,3}) (?:invitations|users)\.$", log[index]["text"])
            if not match:
                raise ValueError
            counts.append(int(match[1]))
        replay = RecordedModel(log[0]["mode"], counts)
        events = []
        session(support, servers, events.append, model=replay)
        if not _same_recording(log, json.loads(json.dumps(events))):
            raise ValueError
    except (KeyError, TypeError, ValueError, RecursionError, OSError):
        raise ValueError(
            "Expected a complete, matching Studio model recording up to 256 KiB"
        ) from None
    return replay, limits, counts


def compare_arbiters(path: Path, model: PilotModel | None = None, *, measurements_first=False):
    """Score two fresh decisions on the same regenerated public revisions."""
    if model is not None and model.mode != "local":
        raise ValueError("Only a local provider can compare arbiters")
    replay, limits, counts = _reconstruct(path)
    expected = min(limits.values())
    prompts = {
        "revisions_only": replay.revisions_prompt,
        "with_measurements": decision_prompt(replay.revisions_prompt, replay.measurements),
    }
    attempts = []
    if model is not None:
        for variant in reversed(prompts) if measurements_first else prompts:
            recorder = _RecordedModel(model, "arbiter", attempts)
            try:
                recorder.count("synthesize", prompts[variant])
            except ProviderError:
                pass  # The trace keeps the failed attempt. Still try the other variant.
            entry = attempts[-1]
            count = entry["count"]
            entry.update(
                variant=variant, capacity_delta=None if count is None else count - expected
            )
    return {
        "mode": "local" if model is not None else "offline",
        "limits": limits,
        "measurements": replay.measurements,
        "revisions": {"support": counts[4], "servers": counts[5]},
        "recorded_answer": counts[6],
        "expected": expected,
        "model_requests": len(attempts),
        "attempts": attempts,
    }


def studio_depth(limits=range(1000)) -> dict:
    """Measure first-recall coverage without running a model or changing Studio."""
    limits = tuple(limits)
    if not limits or any(type(n) is not int or not 0 <= n <= 999 for n in limits):
        raise ValueError("Expected pilot limits from 0 to 999")
    teams = ("support", "servers")
    ranks = {team: [] for team in teams}
    for team in teams:
        for limit in limits:
            # A fresh store prevents earlier lookups from reinforcing later queries.
            with closing(Brain(Path(":memory:"))) as brain:
                sources = seed_memory(brain, team, limit)
                hits = brain.recall(STUDIO_TASK, k=len(sources), reinforce=False)
            target = f"Pilot capacity: {limit}"
            rank = next((i for i, h in enumerate(hits, 1) if h["text"] == target), None)
            ranks[team].append(rank)
    coverage = []
    for k in range(1, 7):
        counts = {
            team: sum(rank is not None and rank <= k for rank in ranks[team]) for team in teams
        }
        # Independent stores: both records are available on the Cartesian product.
        coverage.append(dict(k=k, **counts, pairs=counts["support"] * counts["servers"]))
    return {
        "limits_per_team": len(limits),
        "total_pairs": len(limits) ** 2,
        "coverage": coverage,
        "first_top1_miss": {
            team: next(
                (n for n, rank in zip(limits, ranks[team], strict=True) if rank != 1), None
            )
            for team in teams
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--local", action="store_true", help="Use up to 128 local model calls")
    group.add_argument(
        "--studio-depth", action="store_true", help="Sweep studio recall offline"
    )
    options = parser.add_mutually_exclusive_group()
    options.add_argument(
        "--revisions-only",
        action="store_true",
        help="With --local, omit measurements from the arbiter prompt",
    )
    options.add_argument(
        "--compare-arbiters",
        type=Path,
        metavar="FILE",
        help="Reconstruct a Studio recording offline. Add --local for two new decisions",
    )
    parser.add_argument(
        "--measurements-first",
        action="store_true",
        help="Reverse the two local arbitration requests",
    )
    args = parser.parse_args()
    if args.measurements_first and not (args.compare_arbiters and args.local):
        parser.error("--measurements-first requires --local and --compare-arbiters")
    if args.compare_arbiters and args.studio_depth:
        parser.error("Choose either --compare-arbiters or --studio-depth")
    if args.revisions_only and not args.local:
        parser.error("--revisions-only requires --local")
    if args.studio_depth:
        print(json.dumps(studio_depth(), indent=2))
        raise SystemExit
    try:
        provider = PilotModel.configured("local" if args.local else "offline")
        if args.compare_arbiters:
            report = compare_arbiters(
                args.compare_arbiters, provider, measurements_first=args.measurements_first
            )
            print(json.dumps(report, indent=2))
            raise SystemExit
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(evaluate(provider, revisions_only=args.revisions_only), indent=2))
