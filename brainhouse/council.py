"""A synchronous council with explicit handoffs between stages."""

import inspect
import json
from collections.abc import Callable

from .agent import Agent, Respond
from .brain import proposal_references


def _public_text(value: str, stage: str) -> str:
    """Never forward a provider envelope or attributes attached to a string."""
    if not isinstance(value, str):
        raise TypeError(f"Expected text for council {stage}")
    return str.__str__(value)


def _accepts_keyword(method, name: str) -> bool:
    """Check legacy overrides before invoking callbacks that may have side effects."""
    try:
        params = inspect.signature(method).parameters
    except (TypeError, ValueError):
        return False
    return any(
        p.kind == p.VAR_KEYWORD
        or (p.name == name and p.kind in (p.KEYWORD_ONLY, p.POSITIONAL_OR_KEYWORD))
        for p in params.values()
    )


def run_council(
    task: str,
    agents: list[Agent],
    *,
    arbitrate: Respond,
    observe: Callable[[dict], None] | None = None,
) -> dict:
    """Collect proposals before circulating them. Each agent keeps its own episode."""
    task = _public_text(task, "task")
    members = tuple((_public_text(a.name, "participant"), a) for a in agents)
    if len(members) < 2 or len({name for name, _ in members}) != len(members):
        raise ValueError("provide at least two agents with distinct names")
    if any(a.respond is None for _, a in members):
        raise ValueError("all council members need response functions")

    sequence = 0

    def emit(stage, **fields):
        nonlocal sequence
        if observe is not None:
            sequence += 1
            observe({"seq": sequence, "stage": stage, **fields})

    emit("task", text=task)
    proposals = {}
    sources = {}

    def collect_proposal(name, agent):
        if not _accepts_keyword(agent.propose, "on_recall"):
            return agent.propose(task)

        def record_recall(hits):
            if not active:
                raise ValueError("Recall reports must arrive during the proposal")
            refs = proposal_references(hits)
            sources.setdefault(name, []).extend(refs)
            emit("recall", agent=name, hits=[ref.copy() for ref in refs])

        active = True
        try:
            return agent.propose(task, on_recall=record_recall)
        finally:
            active = False

    for name, agent in members:
        proposals[name] = _public_text(collect_proposal(name, agent), "propose")
        emit("propose", agent=name, text=proposals[name])
    critiques: dict[str, list[str]] = {name: [] for name in proposals}
    for name, critic in members:
        for author, proposal in proposals.items():
            if author != name:
                review = critic.ask(
                    "critique", task, f"Identify a weakness in {author}'s proposal.", proposal
                )
                review = _public_text(review, "critique")
                critiques[author].append(f"{name}: {review}")
                emit("critique", agent=name, target=author, text=review)

    finals = {}
    for name, agent in members:
        revision = agent.ask(
            "revise",
            task,
            "Revise your proposal and explain what changed.",
            proposals[name],
            *critiques[name],
        )
        finals[name] = _public_text(revision, "revise")
        emit("revise", agent=name, text=finals[name])
    decision = arbitrate(
        "synthesize", f"{task}\nGive a decision and preserve dissent.\n" + json.dumps(finals)
    )
    synthesis = _public_text(decision, "synthesize")
    emit("synthesize", text=synthesis)
    saved = {}
    for name, agent in members:
        episode = {
            "task": task,
            "my_final": finals[name],
            "critiques_received": critiques[name],
            "synthesis": synthesis,
        }
        text = json.dumps(episode, ensure_ascii=False)
        if name in sources and _accepts_keyword(agent.learn, "meta"):
            saved[name] = agent.learn(
                text, kind="episode", meta={"proposal_sources": sources[name]}
            )
        else:
            saved[name] = agent.learn(text, kind="episode")
        if type(saved[name]) is not int or not 0 < saved[name] < 2**63:
            raise ValueError("Expected a local episode ID from storage")
    emit("saved", episodes=saved.copy())
    return {
        "proposals": proposals,
        "critiques": critiques,
        "finals": finals,
        "synthesis": synthesis,
        "episodes": saved,
    }
