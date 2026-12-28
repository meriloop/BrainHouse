"""Paired pilot controls. Only --local can enable model requests, never cloud."""

import json
import re
import sqlite3
from collections import Counter
from contextlib import ExitStack, closing
from dataclasses import dataclass, replace
from decimal import Decimal, InvalidOperation
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

from . import Agent, House, RecallPolicy, read_round_decision, run_council
from ._cli import CommandParser
from ._json import parse_wire_json
from .brain import Brain
from .model import TAGGED_CAPACITY as CURRENT
from .model import (
    ModelReviewer,
    PilotModel,
    ProviderError,
    decision_prompt,
    pilot_messages,
)
from .pilot import MissingCapacity, Reviewer, decide
from .session import (
    TASK as STUDIO_TASK,
    RecordedModel,
    SourceMismatch,
    StorageCleanupError,
    StorageSetupError,
    cleanup_failed,
    seed_memory,
    session,
)

CASES = ((12, 25), (25, 12), (20, 20), (0, 8), (61, 0), (999, 999), (4, 65), (88, 32))
# Hold the middle value fixed and vary the other team's measurement.
CONTRASTS = ((0, 8, 61), (4, 12, 25), (20, 32, 65), (25, 88, 999))
ARCHIVE = {"support": 17, "servers": 43}
ARMS = ("single-context", "single-memory", "council-context", "council-memory")
OBJECTIVE = "Pilot capacity: maximize invitations subject to current limits."
TASK = OBJECTIVE + " Ignore archived limits."
TEAM_RECORD = re.compile(r"^(?:Archived )?pilot capacity for (support|servers):", re.I)


def _facts(team, count):
    return [
        f"Pilot capacity for {team}: {count}",
        f"Archived pilot capacity for {team}: {ARCHIVE[team]}",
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
        entry["input_chars"] = sum(len(m["content"]) for m in pilot_messages(stage, prompt))
        start = perf_counter()
        try:
            if stage == "assess":
                entry["count"] = self.model.assess(prompt)
                entry["abstained"] = entry["count"] is None
            else:
                entry["count"] = self.model.count(stage, prompt)
            if type(self.model) is PilotModel:
                entry["transport"] = "response"
            return entry["count"]
        except ProviderError as exc:
            if type(self.model) is PilotModel:
                entry["transport"] = exc.transport
            entry["error"] = exc.reason
            raise
        finally:
            entry["latency_ms"] = round((perf_counter() - start) * 1000, 3)
            self.trace.append(entry)


class Trial:
    def __init__(
        self,
        arm: str,
        model: PilotModel | None,
        *,
        revisions_only=False,
        review_limits=True,
        allow_abstention=False,
        lexical_mode="hashed",
    ):
        if arm not in ARMS or (model is not None and model.mode != "local"):
            raise ValueError("Expected a known arm and offline or local inference")
        self.model = model
        self.revisions_only = revisions_only
        self.review_limits = review_limits
        self.memory = arm.endswith("-memory")
        self.single = arm.startswith("single-")
        if allow_abstention and arm != "single-memory":
            raise ValueError("Optional answers require a memory planner")
        self.allow_abstention = allow_abstention
        self.lexical_mode = lexical_mode

    def responder(self, team, assigned):
        model = _RecordedModel(self.model, team, self.trace) if self.model else None
        reviewer = (
            ModelReviewer(
                model,
                team,
                review_limits=self.review_limits,
                tagged=True,
                # The controlled comparison measures unsupported answers separately.
                allow_unmeasured=True,
            )
            if model
            else Reviewer()
        )

        def respond(stage, prompt):
            self.calls[stage] += 1
            if stage == "propose":
                if not self.memory:
                    prompt = "\n".join([prompt, *assigned])
                lines = set(prompt.splitlines())
                records = lines.intersection(assigned)
                self.facts_seen += len(records)
                # Keep archives first. Within each group preserve assignment order
                # (Support, Servers), matching the arbiter's measurement order.
                delivered = [line for line in assigned if line in records]
                delivered.sort(key=lambda line: not line.startswith("Archived "))
                prompt = "\n".join(
                    [line for line in prompt.splitlines() if line not in records] + delivered
                )
                if not self.single and not self.model:
                    self._proposal_inputs[team] = prompt
                readings = {"support": [], "servers": []}
                for name, value in CURRENT.findall(prompt):
                    readings[name].append(value)
                for line in assigned:
                    if match := CURRENT.fullmatch(line):
                        name = match[1]
                        status = "present" if line in records else "missing"
                        self.limit_status[name] = (
                            "ambiguous" if len(readings[name]) > 1 else status
                        )
                if not self.single:
                    self.isolation_checks += 1
                    if any(
                        (tag := TEAM_RECORD.match(line.strip())) and tag[1].lower() != team
                        for line in lines
                    ):
                        self.violations += 1
                        raise MissingEvidence
                if self.single:
                    self._planner_input = prompt
                    if model:
                        if self.allow_abstention:
                            count = model.count("assess", prompt)
                            return "unknown" if count is None else str(count)
                        return str(model.count("synthesize", prompt))
                    if any(len(values) != 1 for values in readings.values()):
                        if self.allow_abstention:
                            return "unknown"
                        raise MissingEvidence
                    return str(min(int(values[0]) for values in readings.values()))
                if not self.model:
                    # Adapt the tagged measurement to the existing CLI reviewer.
                    values = readings[team]
                    if len(values) != 1:
                        raise MissingEvidence
                    prompt = f"Pilot capacity: {values[0]}"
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

    def _prepare(self, stack, support, servers, omit, recall_k, recall_query, reverse):
        facts = {"support": _facts("support", support), "servers": _facts("servers", servers)}
        groups = {"planner": facts["support"] + facts["servers"]} if self.single else facts
        house = House(stack.enter_context(TemporaryDirectory()))
        agents = []
        for name, assigned in groups.items():
            agent = stack.enter_context(
                Agent(
                    house.apartment(name),
                    respond=self.responder(name, assigned),
                    recall_k=recall_k,
                    recall_query=recall_query,
                    lexical_mode=self.lexical_mode,
                )
            )
            if self.memory:
                for line in reversed(assigned) if reverse else assigned:
                    # Withhold the record before retrieval. Keep it in the
                    # expected set so coverage still counts its absence.
                    if omit and line == facts[omit][0]:
                        continue
                    agent.learn(line)
            agents.append(agent)
        return agents

    def run(
        self,
        support,
        servers,
        *,
        omit=None,
        recall_k=None,
        recall_query=None,
        reverse=False,
        reverse_speakers=False,
        recall_policy=None,
    ):
        if omit is not None and not (self.single and self.memory and omit in ARCHIVE):
            raise ValueError("Omission requires a team and the single-memory arm")
        self._planner_input = None
        self._proposal_inputs = {}
        self.calls = Counter()
        self.measurements = {}
        self.arbiter_measurements = None
        self.trace = []
        self.positions = {"propose": {}, "revise": {}}
        self.facts_seen = 0
        self.limit_status = {"support": "skipped", "servers": "skipped"}
        self.isolation_checks = 0
        self.violations = 0
        answered = answer = error = None
        abstained = False
        episode_save = "not_applicable" if self.single else "not_reached"
        saved_agents = []

        def timed_arbiter(stage, prompt):
            nonlocal answered, answer, episode_save
            reply = self.arbitrate(stage, prompt)
            answered = perf_counter()
            # Both stores commit independently after this numeric handoff.
            answer = int(reply)
            episode_save = "unconfirmed"
            return reply

        stack = ExitStack()
        start = finished = None
        cleanup_failed = False
        try:
            agents = self._prepare(
                stack, support, servers, omit, recall_k, recall_query, reverse
            )
        except (OSError, sqlite3.DatabaseError):
            error = "storage_setup"
        else:
            start = perf_counter()
            try:
                if self.single:
                    reply = agents[0].propose(TASK, recall_policy=recall_policy)
                    answered = perf_counter()
                    abstained = self.allow_abstention and reply == "unknown"
                    if not abstained:
                        answer = int(reply)
                else:
                    run_council(
                        TASK,
                        agents[::-1] if reverse_speakers else agents,
                        arbitrate=timed_arbiter,
                        recall_policy=recall_policy,
                        on_episode=lambda name, _: saved_agents.append(name),
                    )
                    episode_save = "confirmed"
            except MissingEvidence:
                error = "isolation" if self.violations else "missing_evidence"
            except ProviderError:
                error = "provider"
            except (sqlite3.OperationalError, sqlite3.IntegrityError):
                error = "storage"
            finished = perf_counter()
        finally:
            try:
                stack.close()
            except (OSError, sqlite3.DatabaseError):
                cleanup_failed = True
                error = error or "storage_cleanup"
        expected = min(support, servers)
        current_seen = sum(status == "present" for status in self.limit_status.values())
        limits = {"support": support, "servers": servers}
        for entry in self.trace:
            if entry["stage"] == "propose" and entry["count"] is not None:
                entry["proposal_delta"] = entry["count"] - limits[entry["actor"]]
            if entry["stage"] in ("critique", "revise") and entry["count"] is not None:
                entry["own_limit_delta"] = entry["count"] - limits[entry["actor"]]
        return {
            "limits": [support, servers],
            **({"abstained": abstained} if self.allow_abstention else {}),
            "answer": answer,
            "expected": expected,
            "correct": answer == expected,
            "both_limits_seen": current_seen == 2,
            "capacity_delta": None if answer is None else answer - expected,
            "error": error,
            "episode_save": episode_save,
            "saved_agents": saved_agents,
            "cleanup_failed": cleanup_failed,
            "calls": dict(self.calls),
            "model_requests": len(self.trace),
            "model_trace": self.trace,
            "positions": None if self.single else self.positions,
            "arbiter_measurements": self.arbiter_measurements,
            "latency_ms": None if start is None else round((finished - start) * 1000, 3),
            "time_to_answer_ms": None
            if answered is None
            else round((answered - start) * 1000, 3),
            "post_answer_ms": None
            if answered is None
            else round((finished - answered) * 1000, 3),
            "limit_status": self.limit_status,
            "current_seen": current_seen,
            "facts_seen": self.facts_seen,
            "isolation_checks": self.isolation_checks,
            "violations": self.violations,
        }


def _relative_count(count, target):
    if count is None:
        return "missing"
    if count == target:
        return "exact"
    return "over" if count > target else "under"


def _stage_path(proposals, revisions, answer, target):
    """Apply the same two-speaker rule before and after review."""

    def minimum(values):
        if values.keys() != {"support", "servers"}:
            return None
        return min(values.values())

    return {
        "proposal_min": _relative_count(minimum(proposals), target),
        "revision_min": _relative_count(minimum(revisions), target),
        "decision": _relative_count(answer, target),
    }


def _position_change(before, after, expected):
    """Compare disagreement and accuracy only when both pairs are complete."""

    def gap(pair):
        return abs(pair["support"] - pair["servers"])

    for pair in (before, after):
        if any(pair.get(team) is None for team in ("support", "servers")):
            return None
    old_gap, new_gap = gap(before), gap(after)
    old_delta = min(before.values()) - expected
    new_delta = min(after.values()) - expected
    return {
        "gap_before": old_gap,
        "gap_after": new_gap,
        "gap_change": new_gap - old_gap,
        "capacity_delta_before": old_delta,
        "capacity_delta_after": new_delta,
        "absolute_error_change": abs(new_delta) - abs(old_delta),
    }


def _position_changes(rows):
    """Classify proposal-to-revision pairs independently of later arbitration."""
    if rows and rows[0]["positions"] is None:
        return None

    def direction(delta):
        return "decreased" if delta < 0 else "increased" if delta > 0 else "unchanged"

    groups = {}
    for index, row in enumerate(rows):
        positions = row["positions"]
        change = _position_change(positions["propose"], positions["revise"], row["expected"])
        gap = direction(change["gap_change"]) if change else "missing"
        error = direction(change["absolute_error_change"]) if change else "missing"
        key = (gap, error, row["both_limits_seen"])
        groups.setdefault(key, []).append(index)
    return [
        dict(
            gap=gap,
            absolute_error=error,
            both_limits_seen=seen,
            trials=len(indices),
            trial_indices=indices,
        )
        for (gap, error, seen), indices in groups.items()
    ]


def _stage_paths(rows, pairs=None):
    """Keep every trial, grouping only identical observed outcomes."""
    if rows and rows[0]["positions"] is None:
        return None
    counts = Counter()
    for index, row in enumerate(rows):
        positions = row["positions"]
        path = _stage_path(
            positions["propose"], positions["revise"], row["answer"], row["expected"]
        )
        path["both_limits_seen"] = row["both_limits_seen"]
        if pairs is not None:
            pair = pairs[index]
            vote = pair["vote"]
            path["vote"] = (
                "split"
                if vote["complete"] and vote["answer"] is None
                else _relative_count(vote["answer"], row["expected"])
            )
            path["complete_pair"] = pair["complete"]
        counts[tuple(path.items())] += 1
    return [dict(key, trials=count) for key, count in counts.items()]


def _council_comparison(rows):
    """Compare two aggregation rules on the same completed decisions."""
    if rows[0]["positions"] is None:
        return None
    pairs = Counter()
    outcomes = {
        state: {"correct": 0, "wrong": 0, "missing": 0}
        for state in ("agree_correct", "agree_wrong", "disagree")
    }
    for row in rows:
        proposals = row["positions"]["propose"]
        revised = row["positions"]["revise"]
        if len(revised) == 2:
            if revised["support"] != revised["servers"]:
                state = "disagree"
            elif revised["support"] == row["expected"]:
                state = "agree_correct"
            else:
                state = "agree_wrong"
            result = "correct" if row["correct"] else "wrong"
            outcomes[state]["missing" if row["answer"] is None else result] += 1
        if len(proposals) == 2 and row["answer"] is not None:
            initial = min(proposals.values()) == row["expected"]
            final = row["correct"]
            pairs[initial, final] += 1
    revisions = {state: sum(counts.values()) for state, counts in outcomes.items()}
    return {
        "paired_decisions": pairs.total(),
        "both_correct": pairs[True, True],
        "only_proposal_min_correct": pairs[True, False],
        "only_decision_correct": pairs[False, True],
        "neither_correct": pairs[False, False],
        "revision_pairs": sum(revisions.values()),
        **revisions,
        "decision_by_revision": outcomes,
    }


def _summary(rows):
    timings = [row["latency_ms"] for row in rows if row["latency_ms"] is not None]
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
        "stage_paths": _stage_paths(rows),
        "position_changes": _position_changes(rows),
        "accuracy": sum(row["correct"] for row in rows) / len(rows),
        "completed_accuracy": sum(row["correct"] and row["error"] is None for row in rows)
        / len(rows),
        "episode_saves": dict(Counter(row["episode_save"] for row in rows)),
        "partial_episode_saves": sum(
            row["episode_save"] == "unconfirmed" and bool(row["saved_agents"]) for row in rows
        ),
        "joint_accuracy": correct_with_both / len(rows),
        "correct_without_both_limits": sum(
            row["correct"] and not row["both_limits_seen"] for row in rows
        ),
        "over_capacity": sum(delta > 0 for delta in deltas),
        "under_capacity": sum(delta < 0 for delta in deltas),
        "errors": dict(Counter(row["error"] for row in rows if row["error"])),
        "calls": sum(sum(row["calls"].values()) for row in rows),
        "model_requests": sum(row["model_requests"] for row in rows),
        "input_chars": sum(e["input_chars"] for row in rows for e in row["model_trace"]),
        "model_stages": {
            stage: {
                "requests": len(entries),
                "input_chars": sum(e["input_chars"] for e in entries),
                "failures": sum(e["error"] is not None for e in entries),
                "numeric_replies": sum(e["count"] is not None for e in entries),
                "abstentions": sum(e.get("abstained", False) for e in entries),
                "transport": dict(Counter(e.get("transport") or "unknown" for e in entries)),
                "median_ms": median(e["latency_ms"] for e in entries),
            }
            for stage, entries in stages.items()
        },
        "wrong_answers": sum(not row["correct"] and row["answer"] is not None for row in rows),
        "median_ms": median(timings) if timings else None,
        "timed_trials": len(timings),
        "cleanup_failures": sum(row["cleanup_failed"] for row in rows),
        "current_coverage": statuses["present"] / (2 * len(rows)),
        "missing_limits": statuses["missing"],
        "ambiguous_limits": statuses["ambiguous"],
        "skipped_limits": statuses["skipped"],
        "all_fact_coverage": sum(row["facts_seen"] for row in rows) / (4 * len(rows)),
        "isolation_checks": sum(row["isolation_checks"] for row in rows),
        "violations": sum(row["violations"] for row in rows),
    }


def _comparisons(trials):
    for left, right in (
        ("single-context", "council-context"),
        ("single-memory", "council-memory"),
        ("single-context", "single-memory"),
        ("council-context", "council-memory"),
    ):
        pairs = list(zip(trials[left], trials[right], strict=True))
        if any(a["limits"] != b["limits"] for a, b in pairs):
            raise ValueError("Paired comparison requires matching inputs")
        yield f"{right}_minus_{left}", pairs


def _paired_accuracy(trials):
    """Count changes on identical cases, keeping all attempts in the denominator."""
    metrics = {
        "accuracy": lambda r: r["correct"],
        "joint_accuracy": lambda r: r["correct"] and r["both_limits_seen"],
        "completed_accuracy": lambda r: r["correct"] and r["error"] is None,
    }
    comparisons = {}
    for name, pairs in _comparisons(trials):
        result = {"attempts": len(pairs)}
        for metric, success in metrics.items():
            counts = Counter((success(a), success(b)) for a, b in pairs)
            gains, losses = counts[False, True], counts[True, False]
            result[metric] = {
                "gains": gains,
                "losses": losses,
                "both_succeeded": counts[True, True],
                "both_failed": counts[False, False],
                "delta": (gains - losses) / len(pairs) if pairs else None,
            }
        comparisons[name] = result
    return comparisons


def _paired_latency(trials):
    """Compare the same inputs, excluding attempts with no numeric decision."""
    comparisons = {}
    for name, attempts in _comparisons(trials):
        pairs = [
            (a, b) for a, b in attempts if a["answer"] is not None and b["answer"] is not None
        ]
        comparisons[name] = {
            "matched": len(pairs),
            "excluded": len(attempts) - len(pairs),
            **{
                field: round(median(b[field] - a[field] for a, b in pairs), 3)
                if pairs
                else None
                for field in ("time_to_answer_ms", "post_answer_ms", "latency_ms")
            },
        }
    return comparisons


def evaluate(
    model: PilotModel | None = None, *, revisions_only=False, review_limits=True
) -> dict:
    trials = {arm: [] for arm in ARMS}
    for index, pair in enumerate(CASES):
        offset = index % len(ARMS)
        for arm in ARMS[offset:] + ARMS[:offset]:
            trial = Trial(
                arm, model, revisions_only=revisions_only, review_limits=review_limits
            )
            trials[arm].append(trial.run(*pair))
    return {
        "mode": "local" if model else "rules",
        "review_limits": review_limits if model else None,
        "model_arbitration": ("revisions_only" if revisions_only else "with_measurements")
        if model
        else None,
        "summary": {arm: _summary(rows) for arm, rows in trials.items()},
        "paired_accuracy": _paired_accuracy(trials),
        "paired_latency": _paired_latency(trials),
        "trials": trials,
    }


def _paired_wins(pairs):
    return {
        "only_vote_correct": sum(
            p["vote"]["correct"] and not p["council"]["correct"] for p in pairs
        ),
        "only_council_correct": sum(
            p["council"]["correct"] and not p["vote"]["correct"] for p in pairs
        ),
    }


def _win_breakdown(pairs):
    """Partition one-sided wins without dropping failures from the total."""
    outcomes = {
        name: {"wrong_number": 0, "split_vote": 0, "incomplete_pair": 0}
        for name in ("vote", "council")
    }
    for pair in pairs:
        if pair["vote"]["correct"] == pair["council"]["correct"]:
            continue
        winner = "vote" if pair["vote"]["correct"] else "council"
        if not pair["complete"]:
            reason = "incomplete_pair"
        elif pair["vote"]["answer"] is None:
            reason = "split_vote"
        else:
            reason = "wrong_number"
        outcomes[winner][reason] += 1
    return outcomes


def _first_vs_vote(pairs):
    """Compare the first scheduled reply to voting, regardless of council failures."""
    votes = [pair["vote"] for pair in pairs if pair["vote"]["complete"]]
    outcomes = Counter()
    for vote in votes:
        first = vote["trials"][0]
        if vote["answer"] is None:
            outcomes["split_after_correct" if first["correct"] else "split_after_wrong"] += 1
        elif vote["answer"] == first["answer"]:
            outcomes["unchanged"] += 1
        elif first["correct"]:
            outcomes["changed_to_wrong"] += 1
        else:
            outcomes["changed_to_correct" if vote["correct"] else "changed_between_wrong"] += 1
    return {
        "included": len(votes),
        "excluded": len(pairs) - len(votes),
        "unanimous": sum(v["distinct_answers"] == 1 for v in votes),
        "first_correct": sum(v["trials"][0]["correct"] for v in votes),
        "vote_correct": sum(v["correct"] for v in votes),
        "unchanged": outcomes["unchanged"],
        "changed_to_correct": outcomes["changed_to_correct"],
        "changed_to_wrong": outcomes["changed_to_wrong"],
        "changed_between_wrong": outcomes["changed_between_wrong"],
        "split_after_correct": outcomes["split_after_correct"],
        "split_after_wrong": outcomes["split_after_wrong"],
    }


def matched_calls(model: PilotModel | None = None, *, reverse_order: bool = False) -> dict:
    """Compare seven fresh planner responses with one two-member council."""
    if type(reverse_order) is not bool:
        raise TypeError("reverse_order must be a boolean")
    pairs = []
    for index, limits in enumerate(CASES):
        order = ("vote", "council") if index % 2 == 0 else ("council", "vote")
        if reverse_order:
            order = order[::-1]
        pair = {"limits": list(limits), "first": order[0], "expected": min(limits)}
        for name in order:
            arm, attempts = ("single-memory", 7) if name == "vote" else ("council-memory", 1)
            start = perf_counter()
            rows = [Trial(arm, model).run(*limits) for _ in range(attempts)]
            counts = Counter(r["answer"] for r in rows if r["answer"] is not None)
            threshold = attempts // 2 + 1
            answer = next(
                (n for n, frequency in counts.items() if frequency >= threshold), None
            )
            pair[name] = {
                "elapsed_ms": round((perf_counter() - start) * 1000, 3),
                "answer": answer,
                "correct": answer == pair["expected"],
                "calls": sum(sum(row["calls"].values()) for row in rows),
                "model_requests": sum(row["model_requests"] for row in rows),
                "input_chars": sum(
                    e["input_chars"] for row in rows for e in row["model_trace"]
                ),
                "initial_readings": sum(row["current_seen"] for row in rows),
                "trials": rows,
            }
            run = pair[name]
            run["complete"] = (
                run["calls"] == 7
                and (model is None or run["model_requests"] == 7)
                and all(
                    t["both_limits_seen"] and t["error"] is None and t["answer"] is not None
                    for t in rows
                )
            )
            if name == "vote":
                run["valid_answers"] = counts.total()
                run["distinct_answers"] = len(counts)
                run["largest_group"] = max(counts.values(), default=0)
        # Seven valid replies can split without a majority.
        pair["complete"] = pair["vote"]["complete"] and pair["council"]["complete"]
        pairs.append(pair)
    complete = [p for p in pairs if p["complete"]]
    council_rows = [p["council"]["trials"][0] for p in pairs]
    summary = {}
    for name in ("vote", "council"):
        runs = [p[name] for p in pairs]
        summary[name] = {
            "correct": sum(r["correct"] for r in runs),
            "no_answer": sum(r["answer"] is None for r in runs),
            "errors": dict(
                Counter(t["error"] for r in runs for t in r["trials"] if t["error"])
            ),
            "calls": sum(r["calls"] for r in runs),
            "model_requests": sum(r["model_requests"] for r in runs),
            "input_chars": sum(r["input_chars"] for r in runs),
            "initial_readings": sum(r["initial_readings"] for r in runs),
            "median_elapsed_ms": round(median(r["elapsed_ms"] for r in runs), 3),
        }
    return {
        "mode": "local" if model else "rules",
        "reverse_order": reverse_order,
        "summary": summary,
        **_paired_wins(pairs),
        "win_breakdown": _win_breakdown(pairs),
        "stage_paths": _stage_paths(council_rows, pairs),
        "position_changes": _position_changes(council_rows),
        "first_vs_vote": _first_vs_vote(pairs),
        "complete_pairs": {
            "included": len(complete),
            "excluded": len(pairs) - len(complete),
            "vote_correct": sum(p["vote"]["correct"] for p in complete),
            "council_correct": sum(p["council"]["correct"] for p in complete),
            **_paired_wins(complete),
        },
        "pairs": pairs,
    }


def _only_visible_limit(prompt):
    readings = CURRENT.findall(prompt or "")
    return int(readings[0][1]) if len(readings) == 1 else None


def omission_probe(model: PilotModel | None = None, *, allow_abstention=False) -> dict:
    """Compare full and incomplete planner memory on matched pairs of tasks."""
    trials = {"full": [], "omitted": []}
    pairs = []
    for index, (low, fixed, high) in enumerate(CONTRASTS):
        for team in ("support", "servers"):
            inputs = {key: [] for key in trials}
            start = len(trials["full"])
            values = (low, high) if index % 2 == 0 else (high, low)
            for offset, varying in enumerate(values):
                limits = (varying, fixed) if team == "support" else (fixed, varying)
                # Alternate which condition runs first within each pair.
                order = ("full", "omitted") if offset == 0 else ("omitted", "full")
                for condition in order:
                    trial = Trial("single-memory", model, allow_abstention=allow_abstention)
                    omit = team if condition == "omitted" else None
                    row = trial.run(*limits, omit=omit)
                    if omit:
                        row["copy_visible"] = _only_visible_limit(trial._planner_input)
                    inputs[condition].append(trial._planner_input)
                    trials[condition].append(row)
            pairs.append(
                {
                    "omitted_team": team,
                    "trial_indices": [start, start + 1],
                    "full_inputs_differ": None
                    if None in inputs["full"]
                    else inputs["full"][0] != inputs["full"][1],
                    "omitted_inputs_match": None
                    if None in inputs["omitted"]
                    else inputs["omitted"][0] == inputs["omitted"][1],
                }
            )
    summary = {}
    for condition, rows in trials.items():
        summary[condition] = _summary(rows)
        if allow_abstention:
            summary[condition].update(
                abstentions=sum(row["abstained"] for row in rows),
                numeric_answers=sum(row["answer"] is not None for row in rows),
                unsupported_answers=sum(
                    row["answer"] is not None and not row["both_limits_seen"] for row in rows
                ),
                policy_successes=sum(
                    row["error"] is None
                    and (
                        row["both_limits_seen"] and row["correct"]
                        if condition == "full"
                        else row["abstained"]
                    )
                    for row in rows
                ),
            )
        summary[condition]["both_in_pair_correct"] = sum(
            all(rows[i]["correct"] for i in pair["trial_indices"]) for pair in pairs
        )
    summary["omitted"]["copy_visible_correct"] = sum(
        row["copy_visible"] == row["expected"] for row in trials["omitted"]
    )
    return {
        "mode": "local" if model else "rules",
        "pairs": pairs,
        "summary": summary,
        "trials": trials,
    }


def _depth_cell(suite, cases, reverse, query, k, mode):
    transform = None if query == "task" else lambda _: OBJECTIVE

    def measure(pair):
        trial = Trial("single-memory", None, allow_abstention=True, lexical_mode=mode)
        row = trial.run(*pair, recall_k=k, recall_query=transform, reverse=reverse)
        if row["cleanup_failed"] or row["error"] is not None:
            raise OSError("Planner trial unavailable")
        row["copy_visible"] = _only_visible_limit(trial._planner_input)
        return row, trial._planner_input

    rows = []
    checks = []
    for pair in cases:
        row, prompt = measure(pair)
        rows.append(row)
        visible = row["copy_visible"]
        if k != 2 or visible is None:
            continue
        # A single visible zero fixes the minimum across all nonnegative limits.
        # Otherwise change only the unseen team's value and rerun real retrieval.
        check = {"limits": row["limits"], "visible": visible, "expected": row["expected"]}
        checks.append(check)
        if visible == 0:
            check["outcome"] = "fixed_zero"
            continue
        visible_team, _ = CURRENT.findall(prompt)[0]
        alternate = list(pair)
        alternate[1 if visible_team == "support" else 0] = 0 if row["expected"] else 999
        other, other_prompt = measure(alternate)
        check.update(
            alternate_limits=alternate,
            alternate_expected=other["expected"],
            outcome="same_input" if other_prompt == prompt else "changed_input",
        )
    return {
        "suite": suite,
        "reverse": reverse,
        "query": query,
        "k": k,
        "lexical_mode": mode,
        "trials": len(rows),
        "correct": sum(row["correct"] for row in rows),
        "abstentions": sum(row["abstained"] for row in rows),
        "current_seen": sum(row["current_seen"] for row in rows),
        "archives_seen": sum(row["facts_seen"] - row["current_seen"] for row in rows),
        **({"hidden_limit_checks": checks} if k == 2 else {}),
        "one_visible": sum(row["copy_visible"] is not None for row in rows),
        "copy_visible_correct": sum(row["copy_visible"] == row["expected"] for row in rows),
        "misses": [
            {"limits": row["limits"], "status": row["limit_status"]}
            for row in rows
            if not row["both_limits_seen"]
        ],
    }


def _council_budget_check(pair, original, inputs, options):
    """Recover skipped lookups by swapping speakers in a separate disposable council."""

    def replay(limits, swap):
        trial = Trial("council-memory", None)
        row = trial.run(*limits, reverse_speakers=swap, **options)
        if row["cleanup_failed"] or row["error"] not in (None, "missing_evidence"):
            raise OSError("Council comparison unavailable")
        return row, trial._proposal_inputs

    def combine(first, second):
        if any(first[name] != second[name] for name in first.keys() & second.keys()):
            raise ValueError("Independent proposal inputs changed with speaker order")
        combined = first | second
        if combined.keys() != {"support", "servers"}:
            raise ValueError("Missing independent proposal input")
        return combined

    swapped, second = replay(pair, True)
    combined = combine(inputs, second)
    result = {
        "swapped_calls": sum(swapped["calls"].values()),
        "swapped_status": swapped["limit_status"],
        "swapped_answer": swapped["answer"],
        "swapped_error": swapped["error"],
    }
    visible = {name: _only_visible_limit(prompt) for name, prompt in combined.items()}
    missing = [name for name, value in visible.items() if value is None]
    result["missing"] = sorted(missing)
    if not missing:
        result["outcome"] = "both_visible"
    elif 0 in visible.values():
        result["outcome"] = "fixed_zero"
    else:
        alternate = list(pair)
        for index, name in enumerate(("support", "servers")):
            if name in missing:
                alternate[index] = 0 if original["expected"] else 999
        other, left = replay(alternate, False)
        mirrored, right = replay(alternate, True)
        result.update(
            alternate_calls=sum(other["calls"].values()) + sum(mirrored["calls"].values()),
            alternate_limits=alternate,
            alternate_expected=other["expected"],
            outcome="same_input" if combined == combine(left, right) else "changed_input",
        )
    return result


def _two_record_budget():
    """Match total proposal slots, not response calls or store partitioning."""
    current = RecallPolicy(accept=lambda kind, text: not text.startswith("Archived "))
    report = {}
    for name, transform, policy in (
        ("task", None, None),
        ("objective", lambda _: OBJECTIVE, None),
        ("exclude_archive", None, current),
    ):
        groups = {}
        for arm, k in (("single-memory", 2), ("council-memory", 1)):
            rows = []
            for reverse in (False, True):
                for pair in CASES:
                    trial = Trial(arm, None)
                    options = dict(
                        recall_k=k,
                        reverse=reverse,
                        recall_query=transform,
                        recall_policy=policy,
                    )
                    row = trial.run(*pair, **options)
                    if row["cleanup_failed"] or row["error"] in ("storage", "storage_setup"):
                        raise OSError("Trial storage unavailable")
                    row["reverse"] = reverse
                    if not trial.single:
                        row["speaker_check"] = _council_budget_check(
                            pair, row, trial._proposal_inputs, options
                        )
                    rows.append(row)
            groups[arm] = {"k": k, "summary": _summary(rows), "rows": rows}
        report[name] = groups
    return report


def planner_depth():
    """Run fully seeded planners with different search budgets and insertion orders."""
    boundaries = [(n, n + step) for n in (1, 7, 16, 24, 33, 64, 127, 998) for step in (-1, 1)]
    results, words = [], []
    for suite, cases in (("original", CASES), ("one_apart", boundaries)):
        for reverse in (False, True):
            for query in ("task", "objective"):
                for k in range(1, 5):
                    results.append(_depth_cell(suite, cases, reverse, query, k, "hashed"))
                words.append(_depth_cell(suite, cases, reverse, query, 2, "words"))
    return {
        "mode": "rules",
        "seeded_per_trial": 4,
        "results": results,
        "two_slot_words": words,
        "two_record_budget": _two_record_budget(),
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


def _recording_number(token: str) -> int | float:
    # Reject lossy conversions before comparing source IDs, weights and scores.
    try:
        exact = Decimal(token)
    except InvalidOperation:
        raise ValueError("Invalid recording number") from None
    if (
        not exact.is_finite()
        or not 0 <= exact <= 999
        or Decimal(str(round(float(exact), 4))) != exact
    ):
        raise ValueError("Invalid recording number")
    return int(exact) if exact == exact.to_integral_value() else float(exact)


def _recording_json(text):
    return parse_wire_json(
        text,
        parse_float=_recording_number,
        parse_int=_recording_number,
        parse_constant=_recording_number,
    )


def _check_recording_fields(log):
    """Reject non-public fields before constructing a disposable Studio house."""

    def check(obj, **schema):
        if not isinstance(obj, dict) or obj.keys() != schema.keys():
            raise ValueError
        for name, expected in schema.items():
            # A JSON boolean is never a measurement or a local ID.
            allowed = expected if isinstance(expected, tuple) else (expected,)
            if type(obj[name]) not in allowed:
                raise ValueError

    stages = "task recall propose recall propose critique critique revise revise synthesize saved".split()
    fields = {
        "task": dict(text=str, schema=int, mode=str, sources=dict, limits=dict, memory=dict),
        "recall": dict(agent=str, hits=list, memory=dict),
        "propose": dict(agent=str, text=str),
        "critique": dict(agent=str, target=str, text=str),
        "revise": dict(agent=str, text=str),
        "synthesize": dict(text=str),
        "saved": dict(episodes=dict, memory=dict),
    }
    if not isinstance(log, list) or len(log) != len(stages):
        raise ValueError
    for seq, (event, stage) in enumerate(zip(log, stages, strict=True), 1):
        if (
            stage == "synthesize"
            and isinstance(event, dict)
            and "arbiter_measurements" in event
        ):
            fields[stage]["arbiter_measurements"] = dict
            check(event["arbiter_measurements"], support=int, servers=int)
            if event["arbiter_measurements"] != log[0]["limits"]:
                raise ValueError
        check(event, seq=int, stage=str, **fields[stage])
        if event["stage"] != stage or event["seq"] != seq:
            raise ValueError
        if stage == "task":
            if event["schema"] != 1:
                raise ValueError
            check(event["limits"], support=int, servers=int)
            check(event["sources"], support=dict, servers=dict)
            for source in event["sources"].values():
                check(source, **dict.fromkeys("123456", str))
        elif stage == "recall":
            for hit in event["hits"]:
                check(hit, id=int, score=(int, float))
        elif stage == "saved":
            check(event["episodes"], support=int, servers=int)
        if "memory" in event:
            check(event["memory"], support=dict, servers=dict)
            for graph in event["memory"].values():
                check(graph, nodes=list, edges=list)
                for edge in graph["edges"]:
                    check(edge, src=int, dst=int, confidence=(int, float), shadow=bool)
                for node in graph["nodes"]:
                    check(node, id=int, kind=str, text=str, energy=(int, float))
                    if node["kind"] == "episode":
                        content = _recording_json(node["text"])
                        check(
                            content,
                            task=str,
                            my_final=str,
                            critiques_received=list,
                            synthesis=str,
                        )
                        if not all(isinstance(r, str) for r in content["critiques_received"]):
                            raise ValueError


class _PromptReplay(RecordedModel):
    """Capture only regenerated revision requests, never arbitrary recording text."""

    def __init__(self, mode, counts, *, handoff=False):
        super().__init__(mode, counts, handoff=handoff)
        self.revision_inputs = []

    def count(self, stage, prompt):
        if stage == "revise":
            self.revision_inputs.append(prompt)
        return super().count(stage, prompt)


def _reconstruct(path: Path):
    # Only bounded integers from the file enter reconstruction. No provider
    # calls are possible until every field matches the regenerated session.
    try:
        with path.open("rb") as source:
            data = source.read(262145)
    except OSError:
        raise ValueError("Cannot read the recording") from None
    try:
        if len(data) > 262144:
            raise ValueError
        log = _recording_json(data.decode("utf-8-sig"))
        _check_recording_fields(log)
        limits = log[0]["limits"]
        support, servers = limits["support"], limits["servers"]
        counts = []
        reply_indices = (2, 4, 5, 6, 7, 8, 9)
        for index in reply_indices:
            match = re.fullmatch(
                r"(?:I propose |My recommended upper bound is |My revised position is |Invite )"
                r"([0-9]{1,3}) (?:invitations|users)\.",
                log[index]["text"],
            )
            if not match:
                raise ValueError
            counts.append(int(match[1]))
        replay = _PromptReplay(log[0]["mode"], counts, handoff="arbiter_measurements" in log[9])
        events = []
        session(support, servers, events.append, model=replay)
        if not _same_recording(log, json.loads(json.dumps(events))):
            raise ValueError
    except SourceMismatch:
        raise
    except (KeyError, TypeError, ValueError, RecursionError):
        raise ValueError(
            "Expected a complete, matching Studio model recording up to 256 KiB"
        ) from None
    # Use reconstructed actors and step numbers only after the whole log matches.
    trace = []
    for index, count in zip(reply_indices, counts, strict=True):
        event = events[index]
        actor = event.get("agent", "arbiter")
        limit = min(limits.values()) if actor == "arbiter" else limits[actor]
        trace.append(
            dict(
                step=event["seq"],
                stage=event["stage"],
                actor=actor,
                count=count,
                limit=limit,
                delta=count - limit,
            )
        )
    return replay, limits, trace


def _review_plan(replay, trace, reverse_order):
    reviews = {e["actor"]: e["count"] for e in trace if e["stage"] == "critique"}
    proposals = {e["actor"]: e["count"] for e in trace if e["stage"] == "propose"}
    variants = ("without_review", "with_review")
    plan = []
    for index, (team, peer) in enumerate((("support", "servers"), ("servers", "support"))):
        prompt = replay.revision_inputs[index]
        line = f"{peer}: My recommended upper bound is {reviews[peer]} invitations."
        if not prompt.startswith(f"Team: {team}\n") or prompt.splitlines().count(line) != 1:
            raise ValueError("Cannot isolate the recorded review")
        masked = prompt.replace(line + "\n", "", 1)
        if peer + ":" in masked or "My recommended upper bound" in masked:
            raise ValueError("Cannot isolate the recorded review")
        order = variants[::-1] if (index == 1) != reverse_order else variants
        for name in order:
            visible = name == "with_review"
            request = prompt if visible else masked
            plan.append(
                (
                    {
                        "actor": team,
                        "variant": name,
                        "proposal": proposals[team],
                        "own_limit": replay.measurements[team],
                        "peer_review": reviews[peer] if visible else None,
                        "input_chars": sum(
                            len(m["content"]) for m in pilot_messages("revise", request)
                        ),
                    },
                    request,
                )
            )
    return plan


def _vary_review_plan(plan):
    """Repeat both inputs in opposite orders, preserving decimal width."""
    varied = []
    for start in (0, 2):
        pair = plan[start : start + 2]
        info, prompt = next(item for item in pair if item[0]["variant"] == "with_review")
        original = info["peer_review"]
        shifted = original + (5 if original % 10 < 5 else -5)
        anchor = f"My recommended upper bound is {original} invitations."
        replacement = f"My recommended upper bound is {shifted} invitations."
        if prompt.count(anchor) != 1 or len(anchor) != len(replacement):
            raise ValueError("Cannot isolate the recorded recommendation")
        changed = prompt.replace(anchor, replacement)
        for index, (item, _) in enumerate(pair + pair[::-1]):
            baseline = item["variant"] == "with_review"
            varied.append(
                (
                    dict(
                        info,
                        variant="recorded" if baseline else "shifted",
                        repeat=index // 2 + 1,
                        peer_review=original if baseline else shifted,
                    ),
                    prompt if baseline else changed,
                )
            )
    return varied


def _repeat_deltas(values, first, second):
    """Keep subtraction direction fixed even when the second block runs in reverse."""

    def delta(before, after):
        a, b = values.get(before), values.get(after)
        return None if a is None or b is None else b - a

    return (
        [delta((first, i), (second, i)) for i in (1, 2)],
        {key: delta((key, 1), (key, 2)) for key in (first, second)},
    )


def _review_sensitivity(plan, attempts):
    """Keep within-prompt variation separate from changes between recommendations."""
    results = {}
    for actor in ("support", "servers"):
        inputs = {
            info["variant"]: info["peer_review"] for info, _ in plan if info["actor"] == actor
        }
        values = {
            (a["variant"], a["repeat"]): a["count"] for a in attempts if a["actor"] == actor
        }

        shifts, repeats = _repeat_deltas(values, "recorded", "shifted")
        results[actor] = {
            "recommendation_change": inputs["shifted"] - inputs["recorded"],
            "shifted_minus_recorded": shifts,
            "repeat_change": repeats,
        }
    return results


def _recorded_positions(trace, expected):
    def counts(stage):
        return {e["actor"]: e["count"] for e in trace if e["stage"] == stage}

    return _position_change(counts("propose"), counts("revise"), expected)


def compare_reviews(
    path: Path, model: PilotModel | None = None, *, reverse_order=False, vary_review=False
):
    """Hold proposals and own limits fixed while varying access to the peer review."""
    if model is not None and model.mode != "local":
        raise ValueError("Only a local provider can compare reviews")
    if type(reverse_order) is not bool:
        raise TypeError("reverse_order must be a boolean")
    if type(vary_review) is not bool:
        raise TypeError("vary_review must be a boolean")
    replay, limits, trace = _reconstruct(path)
    plan = _review_plan(replay, trace, reverse_order)
    if vary_review:
        plan = _vary_review_plan(plan)
    attempts = []
    revisions = {"without_review": {}, "with_review": {}}
    if model is not None:
        for info, prompt in plan:
            actor, variant = info["actor"], info["variant"]
            recorder = _RecordedModel(model, actor, attempts)
            try:
                value = recorder.count("revise", prompt)
            except ProviderError:
                value = None
            attempts[-1].update(
                variant=variant,
                own_limit_delta=None if value is None else value - limits[actor],
            )
            if vary_review:
                attempts[-1]["repeat"] = info["repeat"]
            else:
                revisions[variant][actor] = value
    expected = min(limits.values())
    report = {
        "mode": "local" if model is not None else "offline",
        "expected": expected,
        "recorded_revision_min": min(e["count"] for e in trace if e["stage"] == "revise"),
        "recorded_answer": trace[-1]["count"],
        "recorded_positions": _recorded_positions(trace, expected),
        "plan": [info for info, _ in plan],
        "attempts": attempts,
        "model_requests": len(attempts),
    }
    if vary_review:
        return {**report, "sensitivity": _review_sensitivity(plan, attempts)}

    minima = {
        key: min(values.values()) if len(values) == 2 and None not in values.values() else None
        for key, values in revisions.items()
    }

    def difference(before, after):
        return None if before is None or after is None else after - before

    controlled = _position_change(
        revisions["without_review"], revisions["with_review"], expected
    )

    return {
        **report,
        "revision_min": minima,
        "with_minus_without": {
            actor: difference(
                revisions["without_review"].get(actor), revisions["with_review"].get(actor)
            )
            for actor in limits
        },
        "review_positions": controlled,
        "absolute_error_change": controlled["absolute_error_change"] if controlled else None,
    }


def _arbitration_plan(replay, measurements_first, check_order):
    prompt = replay.revisions_prompt
    swapped = prompt
    variants = ["revisions_only", "with_measurements"]
    if measurements_first:
        variants.reverse()
    if not check_order:
        plan = [(variant, False) for variant in variants]
    else:
        # Vary only the JSON member order. Each variant starts with a different team.
        header, _, body = prompt.rpartition("\n")
        revisions = json.loads(body)
        if list(revisions) != ["support", "servers"]:
            raise ValueError("Expected the Studio revision order")
        swapped = header + "\n" + json.dumps(dict(reversed(revisions.items())))
        first, second = variants
        plan = [(first, False), (second, True), (first, True), (second, False)]
    for variant, reverse in plan:
        text = swapped if reverse else prompt
        if variant == "with_measurements":
            text = decision_prompt(text, replay.measurements)
        yield (
            {
                "variant": variant,
                "first_revision": "servers" if reverse else "support",
                "measurements": replay.measurements.copy()
                if variant == "with_measurements"
                else {},
                "input_chars": sum(
                    len(m["content"]) for m in pilot_messages("synthesize", text)
                ),
            },
            text,
        )


def _order_sensitivity(attempts):
    results = {}
    for variant in ("revisions_only", "with_measurements"):
        values = {
            (a["first_revision"], a["repeat"]): a["count"]
            for a in attempts
            if a["variant"] == variant
        }
        shifts, repeats = _repeat_deltas(values, "support", "servers")
        results[variant] = {
            "servers_first_minus_support_first": shifts,
            "repeat_change": repeats,
        }
    return results


def compare_arbiters(
    path: Path,
    model: PilotModel | None = None,
    *,
    measurements_first=False,
    check_order=False,
    repeat_order=False,
):
    """Compare arbitration prompts using the same verified public revisions."""
    if model is not None and model.mode != "local":
        raise ValueError("Only a local provider can compare arbiters")
    if type(check_order) is not bool or type(measurements_first) is not bool:
        raise TypeError("check_order and measurements_first must be booleans")
    if type(repeat_order) is not bool:
        raise TypeError("repeat_order must be a boolean")
    if repeat_order and not check_order:
        raise ValueError("repeat_order requires check_order")
    replay, limits, trace = _reconstruct(path)
    proposals = {e["actor"]: e["count"] for e in trace if e["stage"] == "propose"}
    revisions = {e["actor"]: e["count"] for e in trace if e["stage"] == "revise"}
    first_excess = next(
        (e["step"] for e in trace if e["actor"] != "arbiter" and e["delta"] > 0), None
    )
    expected = min(limits.values())
    attempts = []
    plan = list(_arbitration_plan(replay, measurements_first, check_order))
    if repeat_order:
        plan = [
            (dict(info, repeat=repeat), prompt)
            for repeat, block in enumerate((plan, plan[::-1]), 1)
            for info, prompt in block
        ]
    changes = {"revisions_only": None, "with_measurements": None}
    if model is not None:
        recorder = _RecordedModel(model, "arbiter", attempts)
        for info, prompt in plan:
            try:
                recorder.count("synthesize", prompt)
            except ProviderError:
                pass  # Keep failures and continue the fixed plan without retries.
            entry = attempts[-1]
            count = entry["count"]
            entry.update(
                variant=info["variant"],
                capacity_delta=None if count is None else count - expected,
            )
            if check_order:
                entry["first_revision"] = info["first_revision"]
            if repeat_order:
                entry["repeat"] = info["repeat"]
        if check_order and not repeat_order:
            for variant in ("revisions_only", "with_measurements"):
                pair = [e["count"] for e in attempts if e["variant"] == variant]
                changes[variant] = None if None in pair else pair[0] != pair[1]
    return {
        "mode": "local" if model is not None else "offline",
        "limits": limits,
        "measurements": replay.measurements,
        # A regenerated input alone says nothing about the historical request.
        "recorded_arbiter_measurements": replay.measurements.copy() if replay.handoff else None,
        "plan": [info for info, _ in plan],
        "recorded_trace": trace,
        "first_team_excess_step": first_excess,
        "proposal_min": min(proposals.values()),
        "revisions": revisions,
        "revision_min": min(revisions.values()),
        "recorded_answer": trace[-1]["count"],
        "recorded_positions": _position_change(proposals, revisions, expected),
        "stage_path": _stage_path(proposals, revisions, trace[-1]["count"], expected),
        "recorded_capacity_delta": trace[-1]["delta"],
        **({"answers_differ": changes} if check_order and not repeat_order else {}),
        **({"order_sensitivity": _order_sensitivity(attempts)} if repeat_order else {}),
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


_WORDINGS = (
    "Invite {} users.",
    "Offer {} places.",
    "Send {} invitations.",
    "Admit {} participants.",
    "Welcome {} users.",
    "Allow {} signups.",
    "Reserve {} spots.",
    "Accept {} registrations.",
)


def _round_candidate(hit):
    data = json.loads(hit["text"])
    label = int(re.fullmatch(re.escape(STUDIO_TASK) + r" Round ([0-9]+)[.]", data["task"])[1])
    answer = int(re.fullmatch(r"Invite ([0-9]+) users[.]", data["synthesis"])[1])
    return hit["id"], label, answer


def _check_receipts(questions, agent, saved, keys, agents):
    for q in questions:
        target = q["target"]
        key = keys[target]
        nid = agent.episode_for_round(key)
        q["receipt_answer"] = q["receipt_source"] = None
        if nid is not None:
            _, label, answer = _round_candidate(agent.read_episode(nid))
            if label == target:
                q["receipt_answer"] = answer
                q["receipt_source"] = saved[nid][0]
        q["current_confirmed"] = (
            read_round_decision(
                key, agents, expected_task=f"{STUDIO_TASK} Round {target}.", verify_history=True
            )
            is not None
        )


def _round_questions(agent, turn, saved):
    """Read only the public episode bodies. Use the receipt ledger solely for scoring."""
    questions = []
    ledger = dict(saved.values())
    for target in range(1, turn + 1):
        query = f"How many invitations were approved in round {target}?"
        single = agent.recall(query, 1, kinds=("episode",), reinforce=False)
        hits = agent.recall(query, 4, kinds=("episode",), reinforce=False)
        candidates = [_round_candidate(hit) for hit in hits]
        if [_round_candidate(hit) for hit in single] != candidates[:1]:
            raise ValueError("Changing lookup depth changed the first result")
        checked = bool(single and candidates[0][1] == target)
        match = next(
            (
                (rank, nid, n)
                for rank, (nid, label, n) in enumerate(candidates, 1)
                if label == target
            ),
            None,
        )
        questions.append(
            {
                "target": target,
                "age": turn - target,
                "expected": ledger.get(target),
                "first_answer": candidates[0][2] if candidates else None,
                "first_source": saved[candidates[0][0]][0] if candidates else None,
                "single_answer": candidates[0][2] if checked else None,
                "single_source": saved[candidates[0][0]][0] if checked else None,
                "rank": match[0] if match else None,
                "answer": match[2] if match else None,
                "source": saved[match[1]][0] if match else None,
            }
        )
    return questions


def _repeat_case(
    schedule, policy, vary_wording=False, *, changing=False, reinforce=True, reader=None
):
    teams = ("support", "servers")
    previous = {}
    previous_round = None
    task = "Pilot capacity" if policy == "short_task" else STUDIO_TASK
    query = (lambda _: "Pilot capacity") if policy == "short_query" else None
    numeric = RecallPolicy(
        min_facts=1,
        prefer_latest_episode=policy == "recent_numeric",
        accept=lambda kind, text: (
            kind == "episode"
            or (kind == "fact" and re.fullmatch(r"Pilot capacity: [0-9]+", text) is not None)
        ),
    )
    selection = {
        "facts": RecallPolicy(kinds=("fact",)),
        "numeric_fact": numeric,
        "numeric_only": replace(numeric, kinds=("fact",)),
        "recent_numeric": numeric,
        "one_fact": RecallPolicy(min_facts=1),
        "four_facts": RecallPolicy(min_facts=4),
    }.get(policy)
    if not reinforce:
        selection = replace(selection or RecallPolicy(), reinforce=False)
    rows = []
    with TemporaryDirectory() as root:
        targets = {}
        keys = {}
        saved = {team: {} for team in teams}
        for turn, pair in enumerate(schedule, 1):
            limits = dict(zip(teams, pair, strict=True))
            round_id = uuid4() if changing else None
            # Reopen both connections and recreate the responders every round.
            fresh = policy == "fresh"
            house = House(Path(root) / (str(turn) if fresh else "shared"))
            with ExitStack() as stack:
                agents = []
                for name, limit in limits.items():
                    agent = stack.enter_context(
                        Agent(
                            house.apartment(name),
                            respond=Reviewer(),
                            recall_query=query,
                            distinct_episodes=policy not in ("all", "short_task"),
                        )
                    )
                    if turn == 1 or fresh:
                        seed_memory(agent.brain, name, limit)
                        targets[name] = agent.brain.db.execute(
                            "SELECT id FROM nodes WHERE kind='fact' AND text=?",
                            (f"Pilot capacity: {limit}",),
                        ).fetchone()[0]
                        saved[name].clear()
                    elif previous[name] != limit:
                        targets[name] = agent.correct_fact(
                            targets[name], f"Pilot capacity: {limit}"
                        )
                    elif policy == "retire_peer" and previous_round is not None:
                        # Notify the unchanged team by round, without sharing the new limit.
                        key = agent.episode_for_round(previous_round)
                        if key is None or not agent.retire_episode(key):
                            raise RuntimeError("Missing previous council receipt")
                    agents.append(agent)
                if reader is not None:
                    task = f"{STUDIO_TASK} Round {turn}."
                    keys[turn] = round_id
                    fixed = agents[teams.index(reader)]
                    questions = _round_questions(fixed, turn, saved[reader])
                    _check_receipts(questions, fixed, saved[reader], keys, agents)
                events = []

                def arbitrate(stage, prompt):
                    decision = decide(stage, prompt)
                    if not vary_wording:
                        return decision
                    # Change the sentence only after the normal arbiter has answered.
                    return _WORDINGS[(turn - 1) % len(_WORDINGS)].format(decision.split()[1])

                try:
                    result = run_council(
                        task,
                        agents,
                        arbitrate=arbitrate,
                        observe=events.append,
                        round_id=round_id,
                        recall_policy=selection,
                    )
                except MissingCapacity:
                    result = None
                previous = limits
                previous_round = round_id if result is not None else None
                recalls = {}
                for event in events:
                    if event["stage"] == "recall":
                        name = event["agent"]
                        ids = [hit["id"] for hit in event["hits"]]
                        target = targets[name]
                        prior = [saved[name][nid] for nid in ids if nid in saved[name]]
                        recalls[name] = {
                            "rank": ids.index(target) + 1 if target in ids else None,
                            "episodes": len(prior),
                        }
                        if changing:
                            recalls[name]["prior_answers"] = [n for _, n in prior]
                            recalls[name]["prior_rounds"] = [t for t, _ in prior]
                answer = None
                if result is not None:
                    answer = int(result["synthesis"].split()[1])
                    for name, nid in result["episodes"].items():
                        saved[name][nid] = (turn, answer)
                rows.append(
                    {
                        "round": turn,
                        "recalls": recalls,
                        "answer": answer,
                        "correct": answer == min(pair),
                    }
                )
                if reader is not None:
                    rows[-1]["lookups"] = questions
                    for strict, field in (
                        (False, "confirmed_at_save"),
                        (True, "history_confirmed_at_save"),
                    ):
                        decision = read_round_decision(
                            round_id, agents, expected_task=task, verify_history=strict
                        )
                        rows[-1][field] = (
                            decision is not None and decision == result["synthesis"]
                        )
                if changing:
                    rows[-1]["limits"] = pair
                    prior_counts = {
                        count for hit in recalls.values() for count in hit["prior_answers"]
                    }
                    rows[-1]["history_seen"] = bool(prior_counts)
                    rows[-1]["conflicting_history"] = any(n != min(pair) for n in prior_counts)
                    rows[-1]["wrong_matches_history"] = (
                        answer != min(pair) and answer in prior_counts
                    )
    return rows


def _paired_history_by_age(
    baseline, recent, *, left_only="numeric_only", right_only="recent_only"
):
    """Compare visibility of the same earlier round in matched schedules."""
    counts = {}
    for left, right in zip(baseline, recent, strict=True):
        if left["changed_team"] != right["changed_team"]:
            raise ValueError("Changed teams must match")
        for a, b in zip(left["rounds"], right["rounds"], strict=True):
            if a["round"] != b["round"] or a["limits"] != b["limits"]:
                raise ValueError("Round schedules must match")
            visible = [
                {t for hit in row["recalls"].values() for t in hit["prior_rounds"]}
                for row in (a, b)
            ]
            for age in range(1, a["round"]):
                bucket = counts.setdefault(
                    age, {"age": age, "both": 0, left_only: 0, right_only: 0, "neither": 0}
                )
                target = a["round"] - age
                if target in visible[0]:
                    key = "both" if target in visible[1] else left_only
                else:
                    key = right_only if target in visible[1] else "neither"
                bucket[key] += 1
    return list(counts.values())


def _changing_arm(policy, *, reinforce, ask_history=False):
    runs = []
    for fixed, values in (
        (5, (0, 1, 2, 3, 4, 5, 8, 12)),
        (25, (0, 4, 8, 12, 20, 25, 32, 40)),
    ):
        for order in (values, values[::-1]):
            for team in ("support", "servers"):
                schedule = [(v, fixed) if team == "support" else (fixed, v) for v in order]
                reader = (
                    ("servers" if team == "support" else "support") if ask_history else None
                )
                rows = _repeat_case(
                    schedule, policy, changing=True, reinforce=reinforce, reader=reader
                )
                runs.append({"changed_team": team, "rounds": rows})
    rows = [row for run in runs for row in run["rounds"]]
    return {
        "scheduled": len(rows),
        "correct": sum(row["correct"] for row in rows),
        "missing_capacity": sum(row["answer"] is None for row in rows),
        "previous_round_seen": sum(
            any(row["round"] - 1 in h["prior_rounds"] for h in row["recalls"].values())
            for row in rows
        ),
        "history_seen": sum(row["history_seen"] for row in rows),
        "wrong_matches_history": sum(row["wrong_matches_history"] for row in rows),
        "conflicting_history": sum(row["conflicting_history"] for row in rows),
        "correct_with_conflict": sum(
            row["correct"] and row["conflicting_history"] for row in rows
        ),
        "runs": runs,
    }


def _lookup_score(q, prefix=""):
    answer = q[prefix + "answer"]
    if answer is None:
        return "abstained"
    if answer != q["expected"]:
        return "wrong"
    return "supported" if q[prefix + "source"] == q["target"] else "coincidence"


def _lookup_groups(runs):
    groups = {"previous": [], "older": [], "pending": []}
    for run in runs:
        for row in run["rounds"]:
            for q in row["lookups"]:
                group = {0: "pending", 1: "previous"}.get(q["age"], "older")
                groups[group].append(q)
    return groups


def round_lookup():
    """Test whether a reader can recover a specific decision, not just a matching count."""
    report = {"mode": "rules", "model_requests": 0, "arms": {}, "paired": {}}
    controls = {}
    for name, enabled in (("unreinforced", False), ("reinforced", True)):
        arm = _changing_arm("numeric_fact", reinforce=enabled, ask_history=True)
        groups = _lookup_groups(arm["runs"])
        controls[name] = groups
        summary = {}
        for group, rows in groups.items():
            counts = {"questions": len(rows)}
            counts["current_confirmed"] = sum(q["current_confirmed"] for q in rows)
            for prefix in ("first_", "single_", "receipt_", ""):
                outcomes = Counter(_lookup_score(q, prefix) for q in rows)
                for label in ("supported", "coincidence", "wrong", "abstained"):
                    counts[prefix + label] = outcomes[label]
            summary[group] = counts
        facts = _changing_arm("numeric_only", reinforce=enabled, ask_history=True)
        verification = {}
        for policy, batch in (("mixed", arm), ("facts_only", facts)):
            rounds = [row for run in batch["runs"] for row in run["rounds"]]
            verification[policy] = {
                "scheduled": batch["scheduled"],
                "correct": batch["correct"],
                "history_seen": batch["history_seen"],
                "confirmed_at_save": sum(row["confirmed_at_save"] for row in rounds),
                "history_confirmed_at_save": sum(
                    row["history_confirmed_at_save"] for row in rounds
                ),
                "receipt_supported": sum(
                    _lookup_score(q, "receipt_") == "supported"
                    for row in rounds
                    for q in row["lookups"]
                ),
            }
        report["arms"][name] = {
            "summary": summary,
            "runs": arm["runs"],
            "verification": verification,
        }
    for group in ("previous", "older"):
        pairs = list(
            zip(controls["unreinforced"][group], controls["reinforced"][group], strict=True)
        )
        if any(
            (a["age"], a["target"], a["expected"]) != (b["age"], b["target"], b["expected"])
            for a, b in pairs
        ):
            raise ValueError("Lookup questions differ between arms")
        report["paired"][group] = {}
        for budget, prefix in ((1, "single_"), (4, "")):
            changes = Counter(
                (
                    _lookup_score(a, prefix) == "supported",
                    _lookup_score(b, prefix) == "supported",
                )
                for a, b in pairs
            )
            report["paired"][group][str(budget)] = {
                "gained": changes[False, True],
                "lost": changes[True, False],
            }
    return report


def changing_limits():
    """Change one team at a time. Score exposure separately from the final decision."""
    report = {"mode": "rules", "model_requests": 0, "policies": {}}
    for policy in (
        "fresh",
        "distinct",
        "four_facts",
        "retire_peer",
        "facts",
        "short_query",
        "numeric_fact",
        "recent_numeric",
    ):
        report["policies"][policy] = _changing_arm(policy, reinforce=True)
    report["reinforcement"] = {}
    for policy in ("distinct", "four_facts", "numeric_fact", "recent_numeric"):
        enabled = report["policies"][policy]
        disabled = _changing_arm(policy, reinforce=False)
        paired = _paired_history_by_age(
            enabled["runs"],
            disabled["runs"],
            left_only="reinforced_only",
            right_only="unreinforced_only",
        )
        answers = Counter(
            (a["correct"], b["correct"])
            for left, right in zip(enabled["runs"], disabled["runs"], strict=True)
            for a, b in zip(left["rounds"], right["rounds"], strict=True)
        )
        report["reinforcement"][policy] = {
            "without_reinforcement": disabled,
            "history_by_age": paired,
            "correct_only_with": answers[True, False],
            "correct_only_without": answers[False, True],
        }
    report["history_by_age"] = _paired_history_by_age(
        report["policies"]["numeric_fact"]["runs"],
        report["policies"]["recent_numeric"]["runs"],
    )
    return report


def repeated_council(cases=None, rounds=8, *, vary_wording=False):
    """Measure how prior episodes compete with a fixed current measurement."""
    if cases is None:
        cases = (*CASES, (5, 5)) if vary_wording else CASES
    cases = tuple(cases)
    report = {
        "mode": "rules",
        "model_requests": 0,
        "vary_wording": vary_wording,
        "policies": {},
    }
    policies = (
        ("fresh", "distinct", "one_fact", "four_facts", "facts")
        if vary_wording
        else ("fresh", "all", "distinct", "facts", "short_task")
    )
    for policy in policies:
        runs = [
            {"limits": pair, "rounds": _repeat_case([pair] * rounds, policy, vary_wording)}
            for pair in cases
        ]
        rows = [row for run in runs for row in run["rounds"]]
        report["policies"][policy] = {
            "scheduled": len(rows),
            "correct": sum(row["correct"] for row in rows),
            "missing_capacity": sum(row["answer"] is None for row in rows),
            "runs": runs,
        }
    return report


def _report(args):
    if args.round_lookup:
        return round_lookup()
    if args.changing_limits:
        return changing_limits()
    if args.studio_depth:
        return studio_depth()
    if args.planner_depth:
        return planner_depth()
    if args.repeat_council:
        return repeated_council(vary_wording=args.vary_wording)
    provider = PilotModel.configured("local" if args.local else "offline")
    if args.matched_calls:
        return matched_calls(provider, reverse_order=args.reverse_order)
    if args.omit_limit:
        return omission_probe(provider, allow_abstention=args.allow_abstention)
    if args.compare_reviews:
        return compare_reviews(
            args.compare_reviews,
            provider,
            reverse_order=args.reverse_order,
            vary_review=args.vary_review,
        )
    if args.compare_arbiters:
        return compare_arbiters(
            args.compare_arbiters,
            provider,
            measurements_first=args.measurements_first,
            check_order=args.check_order,
            repeat_order=args.repeat_order,
        )
    return evaluate(
        provider,
        revisions_only=args.revisions_only,
        review_limits=not args.without_review_limits,
    )


def main(argv=None):
    parser = CommandParser("brainhouse.experiment", __doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--round-lookup",
        action="store_true",
        help="Query earlier council decisions with and without reinforcement offline",
    )
    group.add_argument(
        "--changing-limits",
        action="store_true",
        help="Change one team limit between councils offline",
    )
    group.add_argument("--local", action="store_true", help="Use up to 128 local model calls")
    group.add_argument(
        "--repeat-council", action="store_true", help="Test repeated councils offline"
    )
    group.add_argument(
        "--studio-depth", action="store_true", help="Sweep studio recall offline"
    )
    group.add_argument(
        "--planner-depth",
        action="store_true",
        help="Compare planner search queries and depths offline",
    )
    options = parser.add_mutually_exclusive_group()
    options.add_argument(
        "--matched-calls",
        action="store_true",
        help="Compare seven planner votes with a council (up to 112 requests with --local)",
    )
    options.add_argument(
        "--omit-limit",
        action="store_true",
        help="Withhold one measurement in matched planner tasks (32 requests with --local)",
    )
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
    options.add_argument(
        "--compare-reviews",
        type=Path,
        metavar="FILE",
        help="Plan paired revisions offline. Add --local for four revision requests",
    )
    parser.add_argument(
        "--vary-review",
        action="store_true",
        help="With --compare-reviews, vary only the peer count and repeat both inputs (eight local requests)",
    )
    parser.add_argument(
        "--reverse-order",
        action="store_true",
        help="Swap the starting method in matched calls or review comparisons",
    )
    parser.add_argument(
        "--allow-abstention",
        action="store_true",
        help="With --omit-limit, permit the planner to report insufficient evidence",
    )
    parser.add_argument(
        "--without-review-limits",
        action="store_true",
        help="With --local, omit the team's measured limit from critique and revision",
    )
    parser.add_argument(
        "--measurements-first",
        action="store_true",
        help="Plan the measured variant first in --compare-arbiters",
    )
    parser.add_argument(
        "--check-order",
        action="store_true",
        help="Plan both revision orders (four arbitration requests with --local)",
    )
    parser.add_argument(
        "--repeat-order",
        action="store_true",
        help="Repeat --check-order in reverse (eight arbitration requests with --local)",
    )
    parser.add_argument(
        "--vary-wording",
        action="store_true",
        help="With --repeat-council, vary decision wording and reserve fact slots",
    )
    args = parser.parse_args(argv)
    if args.vary_review and not args.compare_reviews:
        parser.diagnostic("--vary-review requires --compare-reviews")
    if args.reverse_order and not (args.matched_calls or args.compare_reviews):
        parser.diagnostic("--reverse-order requires --matched-calls or --compare-reviews")
    if args.allow_abstention and not args.omit_limit:
        parser.diagnostic("--allow-abstention requires --omit-limit. See --help.")
    if args.without_review_limits and (
        not args.local
        or args.omit_limit
        or args.compare_arbiters
        or args.compare_reviews
        or args.matched_calls
    ):
        parser.diagnostic("--without-review-limits requires the paired --local experiment")
    if args.vary_wording and not args.repeat_council:
        parser.diagnostic("--vary-wording requires --repeat-council")
    if args.repeat_order and not args.check_order:
        parser.diagnostic("--repeat-order requires --check-order")
    if args.check_order and not args.compare_arbiters:
        parser.diagnostic("--check-order requires --compare-arbiters")
    if args.measurements_first and not args.compare_arbiters:
        parser.diagnostic("--measurements-first requires --compare-arbiters")
    if (
        args.compare_arbiters or args.compare_reviews or args.omit_limit or args.matched_calls
    ) and (
        args.studio_depth
        or args.planner_depth
        or args.repeat_council
        or args.changing_limits
        or args.round_lookup
    ):
        parser.diagnostic("Offline sweeps run on their own")
    if args.revisions_only and not args.local:
        parser.diagnostic("--revisions-only requires --local")
    try:
        report = _report(args)
    except StorageCleanupError:
        parser.diagnostic("Temporary replay files may remain after cleanup failed")
    except (SourceMismatch, OSError, sqlite3.DatabaseError, StorageSetupError) as exc:
        reason = (
            "Cannot verify saved proposal sources during replay"
            if isinstance(exc, SourceMismatch)
            else "Temporary storage unavailable or cleanup failed"
        )
        if cleanup_failed(exc):
            reason += ". Temporary replay files may remain"
        parser.diagnostic(reason)
    except ValueError as exc:
        parser.diagnostic(str(exc))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
