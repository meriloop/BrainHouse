"""An agent owns one connection. The application supplies inference."""

from __future__ import annotations
from collections.abc import Callable
from dataclasses import dataclass
from uuid import UUID
from .brain import Brain, _episode_filter, normalize_kinds, proposal_references
from .house import Apartment
from .semantic import Encoder

Respond = Callable[[str, str], str]


def _plain_text(value: str, label: str) -> str:
    """Copy only the underlying text, without invoking custom formatting."""
    if not isinstance(value, str):
        raise TypeError(f"Expected text for {label}")
    return str.__str__(value)


@dataclass(frozen=True, slots=True)
class RecallPolicy:
    """Narrow proposal retrieval for one task without changing agent settings."""

    kinds: tuple[str, ...] | list[str] | None = None
    k: int | None = None
    min_facts: int | None = None
    accept: Callable[[str, str], bool] | None = None
    require_unique: bool = False
    prefer_latest_episode: bool = False
    prefer_latest_copy: bool = False
    reinforce: bool = True
    episode_round: UUID | None = None
    require_episode: bool = False
    reinforce_fallback: bool = True

    def __post_init__(self):
        _episode_filter(self.episode_round, self.require_episode)
        object.__setattr__(self, "kinds", normalize_kinds(self.kinds))
        if type(self.reinforce_fallback) is not bool:
            raise TypeError("reinforce_fallback must be a boolean")
        if type(self.reinforce) is not bool:
            raise TypeError("reinforce must be a boolean")
        if type(self.prefer_latest_copy) is not bool:
            raise TypeError("prefer_latest_copy must be a boolean")
        if type(self.prefer_latest_episode) is not bool:
            raise TypeError("prefer_latest_episode must be a boolean")
        if type(self.require_unique) is not bool:
            raise TypeError("require_unique must be a boolean")
        if self.accept is not None and not callable(self.accept):
            raise TypeError("accept must be callable")
        for field in ("k", "min_facts"):
            value = getattr(self, field)
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(f"{field} must be a nonnegative integer")


class Agent:
    def __init__(
        self,
        apartment: Apartment,
        persona: str = "",
        *,
        respond: Respond | None = None,
        recall_query: Callable[[str], str] | None = None,
        recall_k: int | None = None,
        recall_kinds: tuple[str, ...] | list[str] | None = None,
        recall_min_facts: int = 0,
        distinct_episodes: bool = True,
        encoder: Encoder | None = None,
        semantic_floor: float = 0.3,
        lexical_floor: float = 0.0,
        lexical_mode: str = "hashed",
        record_skill_events: bool = True,
    ):
        if type(record_skill_events) is not bool:
            raise TypeError("record_skill_events must be a boolean")
        self.record_skill_events = record_skill_events
        if recall_query is not None and not callable(recall_query):
            raise TypeError("recall_query must be callable")
        if recall_k is not None and (type(recall_k) is not int or recall_k < 0):
            raise ValueError("recall_k must be a nonnegative integer")
        if type(distinct_episodes) is not bool:
            raise TypeError("distinct_episodes must be a boolean")
        if type(recall_min_facts) is not int or recall_min_facts < 0:
            raise ValueError("recall_min_facts must be a nonnegative integer")
        self.recall_min_facts = recall_min_facts
        self.distinct_episodes = distinct_episodes
        self.recall_query = recall_query
        self.recall_k = recall_k
        self.recall_kinds = normalize_kinds(recall_kinds)
        self.home = apartment
        self.name = apartment.tenant_id
        self.persona = persona
        self.brain = Brain(
            apartment.brain_db,
            encoder=encoder,
            semantic_floor=semantic_floor,
            lexical_floor=lexical_floor,
            lexical_mode=lexical_mode,
        )
        self.respond = respond
        self.skills: dict[str, Callable[[str], str]] = {}

    def learn(
        self,
        text: str,
        kind: str = "fact",
        *,
        meta: dict | None = None,
        round_id: UUID | None = None,
    ) -> int:
        return self.brain.add(text, kind, meta, round_id=round_id)

    def episode_for_round(self, round_id: UUID) -> int | None:
        return self.brain.episode_for_round(round_id)

    def episode_sources(self, episode_id: int) -> list[dict] | None:
        return self.brain.episode_sources(episode_id)

    def read_episode(self, episode_id: int) -> dict:
        return self.brain.read_episode(episode_id)

    def retire_episode(self, episode_id: int) -> bool:
        return self.brain.retire_episode(episode_id)

    def correct_fact(self, previous_id: int, text: str) -> int:
        return self.brain.correct_fact(previous_id, text)

    def fact_history(self, node_id: int) -> list[dict]:
        return self.brain.fact_history(node_id)

    def recall(
        self,
        query: str,
        k: int = 5,
        *,
        kinds: tuple[str, ...] | list[str] | None = None,
        reinforce: bool = True,
        reinforce_fallback: bool = True,
        min_facts: int = 0,
        accept: Callable[[str, str], bool] | None = None,
        require_unique: bool = False,
        prefer_latest_episode: bool = False,
        prefer_latest_copy: bool = False,
        episode_round: UUID | None = None,
        require_episode: bool = False,
    ) -> list[dict]:
        """Filter records before ranking. Use reinforce=False for inspection."""
        return self.brain.recall(
            query,
            k,
            kinds=kinds,
            reinforce=reinforce,
            reinforce_fallback=reinforce_fallback,
            distinct_episodes=self.distinct_episodes,
            min_facts=min_facts,
            accept=accept,
            require_unique=require_unique,
            prefer_latest_episode=prefer_latest_episode,
            prefer_latest_copy=prefer_latest_copy,
            episode_round=episode_round,
            require_episode=require_episode,
        )

    def add_skill(self, name: str, fn: Callable[[str], str]) -> None:
        """Register a trusted function to run once during each proposal."""
        name = _plain_text(name, "skill name")
        if not callable(fn):
            raise TypeError("Expected a callable skill")
        self.skills[name] = fn

    def _proposal_kinds(self, policy):
        allowed = self.recall_kinds
        if policy is None or policy.kinds is None:
            return allowed
        return tuple(t for t in policy.kinds if allowed is None or t in allowed)

    def propose(
        self,
        task: str,
        *,
        on_recall: Callable[[list], None] | None = None,
        before_skill: Callable[[], None] | None = None,
        before_respond: Callable[[], None] | None = None,
        reinforce: bool = True,
        recall_policy: RecallPolicy | None = None,
    ) -> str:
        """Optionally skip recall reinforcement. Skills and the responder still run."""
        if type(reinforce) is not bool:
            raise TypeError("reinforce must be a boolean")
        if before_skill is not None and not callable(before_skill):
            raise TypeError("before_skill must be callable")
        if before_respond is not None and not callable(before_respond):
            raise TypeError("before_respond must be callable")
        k, minimum = self.recall_k, self.recall_min_facts
        if recall_policy is not None:
            if not isinstance(recall_policy, RecallPolicy):
                raise TypeError("Expected a RecallPolicy")
            reinforce = reinforce and recall_policy.reinforce
            if recall_policy.k is not None:
                k = recall_policy.k if k is None else min(k, recall_policy.k)
            if recall_policy.min_facts is not None:
                minimum = recall_policy.min_facts
        kinds = self._proposal_kinds(recall_policy)
        task = _plain_text(task, "proposal task")
        query = task if self.recall_query is None else self.recall_query(task)
        if not isinstance(query, str):
            raise TypeError("Expected a text search query")
        # Keep the one-argument call for existing recall overrides by default.
        options = {} if kinds is None else {"kinds": kinds}
        if recall_policy is not None and recall_policy.accept is not None:
            options["accept"] = recall_policy.accept
        if recall_policy is not None and recall_policy.episode_round is not None:
            options["episode_round"] = recall_policy.episode_round
            if recall_policy.require_episode:
                options["require_episode"] = True
        if recall_policy is not None and recall_policy.require_unique:
            options["require_unique"] = True
        if recall_policy is not None and recall_policy.prefer_latest_episode:
            options["prefer_latest_episode"] = True
        if recall_policy is not None and recall_policy.prefer_latest_copy:
            options["prefer_latest_copy"] = True
        if recall_policy is not None and not recall_policy.reinforce_fallback:
            options["reinforce_fallback"] = False
        if not reinforce:
            options["reinforce"] = False
        if minimum:
            options["min_facts"] = minimum
        hits = self.recall(query, **options) if k is None else self.recall(query, k, **options)
        notes = [hit["text"] for hit in hits]
        if on_recall:
            on_recall(proposal_references(hits))

        def check_episode():
            if recall_policy is not None and recall_policy.require_episode:
                self.brain._require_episode(recall_policy.episode_round, hits)

        for name, fn in self.skills.items():
            if before_skill is not None:
                before_skill()
            check_episode()
            name = _plain_text(name, "skill name")
            try:
                result = _plain_text(fn(task), "skill result")
            except Exception:
                if self.record_skill_events:
                    self.brain.log_event("skill", task, name, "fail")
                raise
            notes.append(f"{name}: {result}")
            if self.record_skill_events:
                self.brain.log_event("skill", task, name, "ok")
        if before_respond is not None:
            before_respond()
        check_episode()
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
