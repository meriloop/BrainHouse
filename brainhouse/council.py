"""A synchronous council with explicit handoffs between stages."""

import json
from .agent import Agent, Respond


def run_council(task: str, agents: list[Agent], *, arbitrate: Respond) -> dict:
    """Collect proposals before circulating them. Each agent keeps its own episode."""
    if len(agents) < 2 or len({a.name for a in agents}) != len(agents):
        raise ValueError("provide at least two agents with distinct names")
    if any(a.respond is None for a in agents):
        raise ValueError("all council members need response functions")

    proposals = {a.name: a.propose(task) for a in agents}
    critiques: dict[str, list[str]] = {name: [] for name in proposals}
    for critic in agents:
        for author, proposal in proposals.items():
            if author != critic.name:
                review = critic.ask(
                    "critique", task, f"Identify a weakness in {author}'s proposal.", proposal
                )
                critiques[author].append(f"{critic.name}: {review}")

    finals = {
        a.name: a.ask(
            "revise",
            task,
            "Revise your proposal and explain what changed.",
            proposals[a.name],
            *critiques[a.name],
        )
        for a in agents
    }
    synthesis = arbitrate(
        "synthesize", f"{task}\nGive a decision and preserve dissent.\n" + json.dumps(finals)
    )
    for a in agents:
        episode = {
            "task": task,
            "my_final": finals[a.name],
            "critiques_received": critiques[a.name],
            "synthesis": synthesis,
        }
        a.learn(json.dumps(episode, ensure_ascii=False), kind="episode")
    return {
        "proposals": proposals,
        "critiques": critiques,
        "finals": finals,
        "synthesis": synthesis,
    }
