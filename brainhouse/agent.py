"""An agent owns one connection. The application supplies inference."""

from __future__ import annotations
from collections.abc import Callable
from .brain import Brain, proposal_references
from .house import Apartment
from .semantic import Encoder

Respond = Callable[[str, str], str]


class Agent:
    def __init__(
        self,
        apartment: Apartment,
        persona: str = "",
        *,
        respond: Respond | None = None,
        encoder: Encoder | None = None,
        semantic_floor: float = 0.3,
        lexical_floor: float = 0.0,
    ):
        self.home = apartment
        self.name = apartment.tenant_id
        self.persona = persona
        self.brain = Brain(
            apartment.brain_db,
            encoder=encoder,
            semantic_floor=semantic_floor,
            lexical_floor=lexical_floor,
        )
        self.respond = respond
        self.skills: dict[str, Callable[[str], str]] = {}

    def learn(self, text: str, kind: str = "fact", *, meta: dict | None = None) -> int:
        return self.brain.add(text, kind, meta)

    def episode_sources(self, episode_id: int) -> list[dict] | None:
        return self.brain.episode_sources(episode_id)

    def correct_fact(self, previous_id: int, text: str) -> int:
        return self.brain.correct_fact(previous_id, text)

    def fact_history(self, node_id: int) -> list[dict]:
        return self.brain.fact_history(node_id)

    def recall(self, query: str, k: int = 5, *, reinforce: bool = True) -> list[dict]:
        """Pass reinforce=False to inspect the ranking without changing weights."""
        return self.brain.recall(query, k, reinforce=reinforce)

    def add_skill(self, name: str, fn: Callable[[str], str]) -> None:
        """Register a trusted function to run once during each proposal."""
        self.skills[name] = fn

    def propose(self, task: str, *, on_recall: Callable[[list], None] | None = None) -> str:
        hits = self.recall(task)
        notes = [hit["text"] for hit in hits]
        if on_recall:
            on_recall(proposal_references(hits))
        for name, fn in self.skills.items():
            try:
                notes.append(f"{name}: {fn(task)}")
            except Exception:
                self.brain.log_event("skill", task, name, "fail")
                raise
            self.brain.log_event("skill", task, name, "ok")
        return self.ask("propose", task, "Make an independent proposal.", *notes)

    def ask(self, stage: str, task: str, *notes: str) -> str:
        if self.respond is None:
            raise ValueError("Agent needs a response function")
        return self.respond(stage, "\n".join([self.persona, task, *notes]))

    def close(self) -> None:
        self.brain.close()

    def __enter__(self) -> Agent:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
