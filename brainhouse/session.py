"""A disposable, synthetic council with replayable snapshots of real SQLite rows."""

import json
from collections.abc import Callable
from contextlib import ExitStack
from tempfile import TemporaryDirectory

from . import Agent, House, StaleProposal, run_council
from ._json import parse_wire_json
from .brain import Brain
from .model import ModelReviewer, PilotModel, decision_prompt
from .pilot import Reviewer, decide

TASK = "Pilot capacity: how many users can we invite?"
SOURCES = {
    "support": ("Staffing plan", "onboarding", "shift roster", "training"),
    "servers": ("Load test", "compute", "traffic simulation", "failover"),
}


def _pilot_facts(name: str, limit: int) -> list[str]:
    _, resource, method, reserve = SOURCES[name]
    return [
        f"Pilot capacity: {limit}",
        f"Pilot capacity: {resource} budget",
        f"Pilot capacity: {resource} budget verified",
        f"Pilot capacity: {resource} budget verified by {method}",
        f"Pilot capacity: reserve for {reserve}",
        f"Pilot capacity: reserve for {reserve} excluded",
    ]


def seed_memory(brain: Brain, name: str, limit: int) -> dict[int, str]:
    """Populate one fresh studio store, including its five distractors."""
    label = SOURCES[name][0]
    notes = _pilot_facts(name, limit)
    sources = {brain.add(note, kind="fact"): label for note in notes}
    brain.decay(0.95)
    return sources


class EndOfRecording(Exception):
    """A stopped pilot may contain fewer than seven public decisions."""


class StorageSetupError(Exception):
    """The temporary house could not be created before the first event."""


class StorageCleanupError(OSError):
    """The disposable house could not be removed after closing its agents."""


_CLEANUP_NOTE = "Temporary house cleanup also failed."


def cleanup_failed(exc: BaseException) -> bool:
    """Report a secondary failure without revealing OS error details."""
    return _CLEANUP_NOTE in getattr(exc, "__notes__", ())


def _temporary_house(stack: ExitStack) -> House:
    directory = TemporaryDirectory()

    def remove_house(exc_type, exc, traceback):
        try:
            directory.cleanup()
        except OSError:
            # Preserve an earlier provider, storage or connection failure.
            # EndOfRecording is a successful short replay, not a failure.
            if exc is None or isinstance(exc, EndOfRecording):
                raise StorageCleanupError("Temporary cleanup failed") from None
            exc.add_note(_CLEANUP_NOTE)
        return False

    stack.push(remove_house)
    return House(directory.name)


class SourceMismatch(ValueError):
    """Stored episode or proposal references could not be confirmed."""


class RecordedModel:
    """Reconstruct only numeric handoffs. This class has no provider connection."""

    def __init__(self, mode: str, counts: list[int], *, handoff: bool = False):
        if mode not in ("local", "cloud") or not isinstance(counts, list) or len(counts) > 7:
            raise ValueError("Invalid recording")
        if any(type(n) is not int or not 0 <= n <= 999 for n in counts):
            raise ValueError("Invalid recorded decision")
        if type(handoff) is not bool or (handoff and len(counts) != 7):
            raise ValueError("Invalid decision handoff")
        self.handoff = handoff
        self.mode = mode
        self._counts = iter(tuple(counts))
        self.revisions_prompt = None
        self.measurements = {}

    def count(self, stage: str, prompt: str) -> int:
        try:
            return next(self._counts)
        except StopIteration:
            raise EndOfRecording from None


def _snapshot(agent: Agent) -> dict:
    # Only for the disposable demo house. Never expose arbitrary apartment contents.
    db = agent.brain.db
    nodes = [
        dict(id=nid, kind=kind, text=text, energy=round(energy, 4))
        for nid, kind, text, energy in db.execute(
            "SELECT id, kind, text, energy FROM nodes ORDER BY id"
        )
    ]
    edges = [
        dict(src=src, dst=dst, confidence=weight, shadow=bool(shadow))
        for src, dst, weight, shadow in db.execute(
            "SELECT src, dst, confidence, shadow FROM edges ORDER BY src, dst"
        )
    ]
    return {"nodes": nodes, "edges": edges}


def _checked_snapshot(agent: Agent, limit: int, sources: dict, saved: bool) -> dict:
    """Expose only the seeded demo records and, at save time, its checked episode."""
    memory = _snapshot(agent)
    facts = _pilot_facts(agent.name, limit)
    expected = {i: SOURCES[agent.name][0] for i in range(1, len(facts) + 1)}
    nodes = memory["nodes"]
    if (
        sources != expected
        or len(nodes) != len(facts) + int(saved)
        or any(
            (node["id"], node["kind"], node["text"]) != (key, "fact", facts[key - 1])
            for key, node in enumerate(nodes[: len(facts)], 1)
        )
        or (saved and nodes[-1]["kind"] != "episode")
    ):
        raise SourceMismatch("Unexpected pilot memory")
    return memory


class PilotReviewer(Reviewer):
    """Keep the numeric handoff used by the CLI and add public explanations."""

    def __init__(self, team: str):
        super().__init__()
        self.team = "server" if team == "servers" else team

    def __call__(self, stage: str, prompt: str) -> str:
        answer = super().__call__(stage, prompt)
        if stage == "propose":
            return f"Our {self.team} budget allows {self.limit} invitations. {answer}"
        if stage == "critique":
            answer = f"cap={self.limit}"
            peer = int(prompt.rsplit("cap=", 1)[1])
            if peer > self.limit:
                return f"That exceeds our {self.team} limit by {peer - self.limit}. {answer}"
            if peer < self.limit:
                return f"Our {self.team} budget has room for {self.limit - peer} more. {answer}"
            return f"Both limits agree. {answer}"
        cap = int(answer.removeprefix("cap="))
        action = (
            "Keep the invitation count at"
            if cap == self.limit
            else "Lower the invitation count to"
        )
        return f"{action} {cap} to respect both limits. {answer}"


def _decision(stage: str, prompt: str) -> str:
    positions = json.loads(prompt.splitlines()[-1])
    caps = {team: text.split()[-1] for team, text in positions.items()}
    return decide(stage, json.dumps(caps))


def session(
    support: int,
    servers: int,
    publish: Callable[[dict], None],
    *,
    model: PilotModel | RecordedModel | None = None,
) -> dict:
    """Synchronously publish detached frames. Raising in publish stops the run."""
    limits = {"support": support, "servers": servers}
    if any(type(n) is not int or not 0 <= n <= 999 for n in limits.values()):
        raise ValueError("Use whole numbers from 0 to 999")
    with ExitStack() as stack:
        reviewers = {name: ModelReviewer(model, name) for name in limits} if model else {}
        try:
            house = _temporary_house(stack)
            agents = [
                stack.enter_context(
                    Agent(
                        house.apartment(name),
                        respond=reviewers[name] if model else PilotReviewer(name),
                    )
                )
                for name in limits
            ]
        except OSError:
            # Socket errors from publish must still stop the stream immediately.
            raise StorageSetupError("Temporary storage unavailable") from None
        sources = {a.name: seed_memory(a.brain, a.name, limits[a.name]) for a in agents}
        recalled = {}
        revisions = {}
        reviews = {name: [] for name in limits}
        decision = None
        handoff = None

        def observe(event):
            nonlocal decision
            stage = event["stage"]
            if stage == "recall":
                recalled[event["agent"]] = [hit.copy() for hit in event["hits"]]
            elif stage == "critique":
                reviews[event["target"]].append(f"{event['agent']}: {event['text']}")
            elif stage == "revise":
                revisions[event["agent"]] = event["text"]
            elif stage == "synthesize":
                decision = event["text"]
                if handoff is not None:
                    event["arbiter_measurements"] = handoff.copy()
            if stage == "task":
                event.update(
                    schema=1,
                    mode=model.mode if model else "offline",
                    sources={name: labels.copy() for name, labels in sources.items()},
                    limits=limits.copy(),
                )
            if stage in ("task", "recall", "saved"):
                event["memory"] = {
                    a.name: _checked_snapshot(
                        a, limits[a.name], sources[a.name], stage == "saved"
                    )
                    for a in agents
                }
            if stage == "saved":
                for agent in agents:
                    name = agent.name
                    key = event["episodes"][name]
                    # Check exactly the text that the browser will display and export.
                    nodes = event["memory"][name]["nodes"]
                    episodes = [n for n in nodes if n["kind"] == "episode"]
                    if (
                        len(episodes) != 1
                        or episodes[0]["id"] != key
                        or not isinstance(episodes[0]["text"], str)
                    ):
                        raise SourceMismatch("Unexpected episode in saved memory")
                    try:
                        stored = agent.episode_sources(key)
                        content = parse_wire_json(episodes[0]["text"])
                    except (TypeError, ValueError, RecursionError):
                        raise SourceMismatch("Invalid saved episode") from None
                    if not agent.brain.sources_current((key,)):
                        raise SourceMismatch("Saved episode is no longer current")
                    if stored != recalled[name]:
                        raise SourceMismatch("Saved sources differ from proposal recall")
                    if content != {
                        "task": TASK,
                        "my_final": revisions[name],
                        "critiques_received": reviews[name],
                        "synthesis": decision,
                    }:
                        raise SourceMismatch("Saved episode differs from discussion")
            publish(event)

        def arbitrate(stage, prompt):
            nonlocal handoff
            if model is None:
                return _decision(stage, prompt)
            measurements = {
                name: reviewer.measurement
                for name, reviewer in reviewers.items()
                if reviewer.measurement is not None
            }
            if measurements != limits:
                raise SourceMismatch("Unexpected arbitration measurements")
            if not isinstance(model, RecordedModel) or model.handoff:
                handoff = measurements.copy()
            if isinstance(model, RecordedModel):
                # Older recordings reconstruct the prompt without claiming it was sent.
                model.revisions_prompt = prompt
                model.measurements = measurements
            count = model.count(stage, decision_prompt(prompt, measurements))
            return f"Invite {count} users."

        try:
            return run_council(
                TASK, agents, arbitrate=arbitrate, observe=observe, require_current_sources=True
            )
        except StaleProposal:
            raise SourceMismatch("Proposal sources could not be verified") from None
