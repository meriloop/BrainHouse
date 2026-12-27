"""A synchronous council with explicit handoffs between stages."""

import inspect
import json
from collections.abc import Callable
from functools import partial

from .agent import Agent, Respond
from .brain import proposal_references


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
    if len(agents) < 2 or len({a.name for a in agents}) != len(agents):
        raise ValueError("provide at least two agents with distinct names")
    if any(a.respond is None for a in agents):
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

    def record_recall(name, hits):
        # Custom agents may supply full records or reuse their list after returning.
        refs = proposal_references(hits)
        sources[name] = refs
        emit("recall", agent=name, hits=[ref.copy() for ref in refs])

    for a in agents:
        if _accepts_keyword(a.propose, "on_recall"):
            answer = a.propose(task, on_recall=partial(record_recall, a.name))
        else:
            answer = a.propose(task)
        proposals[a.name] = answer
        emit("propose", agent=a.name, text=answer)
    critiques: dict[str, list[str]] = {name: [] for name in proposals}
    for critic in agents:
        for author, proposal in proposals.items():
            if author != critic.name:
                review = critic.ask(
                    "critique", task, f"Identify a weakness in {author}'s proposal.", proposal
                )
                critiques[author].append(f"{critic.name}: {review}")
                emit("critique", agent=critic.name, target=author, text=review)

    finals = {}
    for a in agents:
        finals[a.name] = a.ask(
            "revise",
            task,
            "Revise your proposal and explain what changed.",
            proposals[a.name],
            *critiques[a.name],
        )
        emit("revise", agent=a.name, text=finals[a.name])
    synthesis = arbitrate(
        "synthesize", f"{task}\nGive a decision and preserve dissent.\n" + json.dumps(finals)
    )
    emit("synthesize", text=synthesis)
    saved = {}
    for a in agents:
        episode = {
            "task": task,
            "my_final": finals[a.name],
            "critiques_received": critiques[a.name],
            "synthesis": synthesis,
        }
        text = json.dumps(episode, ensure_ascii=False)
        if a.name in sources and _accepts_keyword(a.learn, "meta"):
            saved[a.name] = a.learn(
                text, kind="episode", meta={"proposal_sources": sources[a.name]}
            )
        else:
            saved[a.name] = a.learn(text, kind="episode")
        if type(saved[a.name]) is not int or not 0 < saved[a.name] < 2**63:
            raise ValueError("Expected a local episode ID from storage")
    emit("saved", episodes=saved.copy())
    return {
        "proposals": proposals,
        "critiques": critiques,
        "finals": finals,
        "synthesis": synthesis,
        "episodes": saved,
    }
