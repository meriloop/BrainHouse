"""A synchronous council with explicit handoffs between stages."""

import inspect
import json
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from graphlib import CycleError, TopologicalSorter
from uuid import UUID

from ._json import parse_wire_json
from .agent import Agent, RecallPolicy, Respond, _plain_text
from .brain import Brain, _known_backend, _proposal_lookup, _round_key, proposal_references


class StaleProposal(RuntimeError):
    """A reported source was replaced, retired or could not be confirmed."""


def _members(agents):
    members = tuple((_plain_text(a.name, "council participant"), a) for a in agents)
    if len(members) < 2 or len({name for name, _ in members}) != len(members):
        raise ValueError("provide at least two agents with distinct names")
    return members


def inspect_round(
    round_id: UUID, agents: list[Agent], *, include_retrieval: bool = False
) -> dict:
    """Compare local receipts without returning text, changing memory or invoking agents."""
    if type(include_retrieval) is not bool:
        raise TypeError("include_retrieval must be a boolean")
    report, _, _ = _inspect_round(
        round_id, _members(agents), include_retrieval=include_retrieval
    )
    return report


def _store_versions(members):
    # data_version covers commits from other connections. total_changes covers
    # writes through this connection, including writes that later roll back.
    versions = {}
    for name, agent in members:
        db = agent.brain.db
        if db.in_transaction:
            raise RuntimeError("Cannot inspect a round inside an open transaction")
        versions[name] = (db, db.total_changes, db.execute("PRAGMA data_version").fetchone()[0])
    return versions


def read_round_decision(
    round_id: UUID,
    agents: list[Agent],
    *,
    expected_task: str,
    verify_history: bool = False,
    unique_fact: Callable[[str, str], bool] | None = None,
    history_rosters: Mapping[UUID, list[Agent]] | None = None,
) -> str | None:
    """Verify cited rounds with a fixed roster or explicit earlier participant lists."""
    _check_fact_filter(unique_fact)
    if type(verify_history) is not bool:
        raise TypeError("verify_history must be a boolean")
    if history_rosters is not None:
        if not isinstance(history_rosters, Mapping):
            raise TypeError("history_rosters must map earlier rounds to their participants")
        if not verify_history or round_id in history_rosters:
            raise ValueError(
                "Use history_rosters only for earlier rounds with verify_history=True"
            )
    return _read_verified(
        round_id,
        agents,
        expected_task,
        verify_history,
        history_rosters=history_rosters,
        unique_fact=unique_fact,
    )


def _utc(value: datetime) -> datetime:
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ValueError("Expected a timezone-aware datetime")
    return value.astimezone(timezone.utc)


def read_decision_at(
    timeline: Mapping[UUID, datetime | None],
    agents: list[Agent],
    *,
    expected_task: str,
    cutoff: datetime,
    unique_fact: Callable[[str, str], bool] | None = None,
) -> tuple[UUID, str] | None:
    """Read the latest currently supported decision in one task's event timeline."""
    _check_fact_filter(unique_fact)
    limit = _utc(cutoff)
    times = {}
    for key, stamp in timeline.items():
        _round_key(key)
        if stamp is None:
            return None
        times[key] = _utc(stamp)
    latest = max((t for t in times.values() if t <= limit), default=None)
    matches = [key for key, stamp in times.items() if stamp == latest]
    if len(matches) != 1:
        return None
    selected = matches[0]
    decision = _read_verified(
        selected, agents, expected_task, True, times, unique_fact=unique_fact
    )
    return (selected, decision) if decision is not None else None


def _covers_receipts(members, task, times):
    """Reject omissions even if only one participant saved the missing round."""
    expected = json.dumps([key.hex.upper() for key in times])
    for _, agent in members:
        db = agent.brain.db
        if db.in_transaction:
            raise RuntimeError("Cannot inspect a round inside an open transaction")
        # Keep known episode bodies in SQLite. Only unlisted receipts
        # need a task check, including malformed or dangling references.
        for (text,) in db.execute(
            """SELECT n.text FROM council_rounds AS r
               LEFT JOIN nodes AS n ON n.id=r.episode_id AND n.kind='episode'
               WHERE typeof(r.round_id) != 'blob'
                  OR hex(r.round_id) NOT IN (SELECT value FROM json_each(?))""",
            (expected,),
        ):
            try:
                saved_task = parse_wire_json(text)["task"]
            except (KeyError, TypeError, ValueError, RecursionError):
                return False
            if not isinstance(saved_task, str) or saved_task == task:
                return False
    return True


def _track_roster(roster, tracked, before):
    """Snapshot a newly reached store before its first read. Names cannot switch stores."""
    members = _members(roster)
    for name, agent in members:
        if name not in tracked:
            before.update(_store_versions([(name, agent)]))
            tracked[name] = agent
        elif tracked[name] is not agent:
            return None
    return members


def _check_fact_filter(predicate):
    if predicate is not None and not callable(predicate):
        raise TypeError("unique_fact must be callable")


def _sole_fact(agent, episode_id, predicate):
    """Confirm the cited ID still uniquely satisfies the caller's fact constraint."""
    refs = agent.episode_sources(episode_id)
    if not refs or len(refs) != 1:
        return False
    found = False
    for key, kind, text in agent.brain._candidate_rows(("fact",), None, identities_only=True):
        match = predicate(kind, text)
        if type(match) is not bool:
            raise TypeError("unique_fact must return a boolean")
        if match:
            if key != refs[0]["id"]:
                return False
            found = True
    return found


def _read_verified(
    round_id,
    agents,
    expected_task,
    verify_history,
    times=None,
    *,
    history_rosters=None,
    unique_fact=None,
):
    task = _plain_text(expected_task, "expected task")
    members = _members(agents)
    before = _store_versions(members)
    if times is not None and not _covers_receipts(members, task, times):
        return None
    _round_key(round_id)
    verified = _verify_graph(
        members,
        before,
        {round_id: set()},
        history_rosters,
        selected=round_id,
        task=task,
        verify_history=verify_history,
        times=times,
        unique_fact=unique_fact,
    )
    return None if verified is None else verified[round_id]


def _verify_graph(
    members,
    before,
    citations,
    history_rosters,
    *,
    selected=None,
    task=None,
    verify_history=True,
    times=None,
    history_cache=None,
    unique_fact=None,
):
    """Validate one saved decision or all recalled rounds under one version check."""
    pending = set(citations)
    validated = {}
    tracked = dict(members)
    rosters = {}
    graph = {}
    decisions = {}
    while pending:
        key = pending.pop()
        roster = members
        if history_rosters is not None and key != selected:
            if key not in history_rosters:
                return None
            roster = _track_roster(history_rosters[key], tracked, before)
            if not roster:
                return None
        rosters[key] = {name for name, _ in roster}
        # Only live checks reuse the direct links of a validated round.
        # Walk all links again so a change in a distant peer is still seen.
        reusable = (
            history_cache is not None
            and selected is None
            and times is None
            and verify_history
            and all(type(agent) is Agent and type(agent.brain) is Brain for _, agent in roster)
        )
        signature = tuple((name, before[name]) for name, _ in roster) if reusable else None
        cached = history_cache.get(key) if reusable else None
        if cached is not None and cached[0] == signature:
            parents = cached[1]
        else:
            parents = {} if verify_history else None
            report, saved_task, synthesis = _inspect_round(key, roster, parents)
            if saved_task is None or not synthesis or not synthesis.strip():
                return None
            if not all(row["status"] == "current" for row in report["participants"].values()):
                return None
            if key == selected:
                if saved_task != task:
                    return None
                if unique_fact is not None and not all(
                    _sole_fact(agent, report["participants"][name]["episode"], unique_fact)
                    for name, agent in roster
                ):
                    return None
                decisions[key] = synthesis
            if times is not None and saved_task != task:
                return None
            if reusable:
                validated[key] = (signature, parents)
        if parents is not None:
            if times is not None and any(
                p not in times or times[p] >= times[key] for p in parents
            ):
                return None
            for parent, citing_names in parents.items():
                citations.setdefault(parent, set()).update(citing_names)
            graph[key] = set(parents)
            pending.update(parents.keys() - graph.keys())
    # A later branch can cite an ancestor that was already inspected.
    if any(not names.issubset(rosters[key]) for key, names in citations.items()):
        return None
    if graph:
        try:
            TopologicalSorter(graph).prepare()
        except CycleError:
            return None
    if before != _store_versions(tracked.items()):
        return None
    if history_cache is not None:
        history_cache.update(validated)
    return decisions


def _matches_roster(content, owner, names):
    """Council episodes carry exactly one labelled critique from every other member."""
    if "critiques_received" not in content and "my_final" not in content:
        # Minimal custom receipts predate the roster check.
        return True
    reviews = content.get("critiques_received")
    if not isinstance(reviews, list) or len(reviews) != len(names) - 1:
        return False
    remaining = names - {owner}
    for review in reviews:
        if not isinstance(review, str):
            return False
        author, separator, _ = review.partition(": ")
        if not separator or author not in remaining:
            return False
        remaining.remove(author)
    return not remaining


def _inspect_round(round_id, members, parents=None, *, include_retrieval=False):
    _round_key(round_id)
    participants = {}
    names = {name for name, _ in members}
    tasks, decisions = [], []
    for name, agent in members:
        if agent.brain.db.in_transaction:
            raise RuntimeError("Cannot inspect a round inside an open transaction")
        key = agent.episode_for_round(round_id)
        row = {"episode": key, "status": "missing"}
        if include_retrieval:
            row.update(source_count=None, proposal_backend=None, proposal_reinforced=None)
        participants[name] = row
        if key is None:
            continue
        try:
            episode = agent.read_episode(key)
            if not isinstance(episode["text"], str):
                raise ValueError
            content = parse_wire_json(episode["text"])
            task, decision = content["task"], content["synthesis"]
            if not _matches_roster(content, name, names):
                raise ValueError
            if not isinstance(task, str) or not isinstance(decision, str):
                raise ValueError
        except (KeyError, TypeError, ValueError, RecursionError):
            row["status"] = "invalid"
            continue
        tasks.append(task)
        decisions.append(decision)
        sources = episode["proposal_sources"]
        if include_retrieval and sources is not None:
            backend, reinforced = _proposal_lookup(episode, sources)
            row.update(
                source_count=len(sources),
                proposal_backend=backend,
                proposal_reinforced=reinforced,
            )
        if episode["retired"]:
            row["status"] = "retired"
        elif sources is None:
            row["status"] = "untracked"
        elif not sources:
            row["status"] = "no_sources"
        else:
            ids = tuple(ref["id"] for ref in sources)
            if episode.get("has_replaced_source") or not agent.brain.sources_current(ids):
                row["status"] = "outdated"
                continue
            row["status"] = "current"
            if parents is not None:
                try:
                    for parent in agent.brain._source_rounds(ids):
                        parents.setdefault(parent, set()).add(name)
                except ValueError:
                    row["status"] = "invalid"
    complete = len(tasks) == len(members)
    report = {
        "participants": participants,
        "same_task": len(set(tasks)) == 1 if complete else None,
        "same_synthesis": len(set(decisions)) == 1 if complete else None,
    }
    task = tasks[0] if report["same_task"] else None
    synthesis = decisions[0] if report["same_synthesis"] else None
    return report, task, synthesis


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
    on_episode: Callable[[str, int], None] | None = None,
    round_id: UUID | None = None,
    recall_policy: RecallPolicy | None = None,
    require_current_sources: bool = False,
    history_rosters: Mapping[UUID, list[Agent]] | None = None,
) -> dict:
    """Collect proposals before circulating them. Each agent keeps its own episode."""
    if on_episode is not None and not callable(on_episode):
        raise TypeError("on_episode must be callable")
    task = _plain_text(task, "council task")
    members = _members(agents)
    if any(a.respond is None for _, a in members):
        raise ValueError("all council members need response functions")
    if type(require_current_sources) is not bool:
        raise TypeError("require_current_sources must be a boolean")
    if history_rosters is not None:
        if not isinstance(history_rosters, Mapping):
            raise TypeError("history_rosters must map earlier rounds to their participants")
        if not require_current_sources or (
            round_id is not None and round_id in history_rosters
        ):
            raise ValueError("Use earlier history_rosters with require_current_sources=True")
        if any(not isinstance(getattr(a, "brain", None), Brain) for _, a in members):
            raise TypeError("Checking history requires Brain storage")
    if require_current_sources and any(
        not _accepts_keyword(a.propose, "on_recall")
        or not callable(getattr(getattr(a, "brain", None), "sources_current", None))
        for _, a in members
    ):
        raise TypeError("Checking sources requires recall reports and local source checks")
    proposal_options = {}
    selected_round = None
    if recall_policy is not None:
        if not isinstance(recall_policy, RecallPolicy):
            raise TypeError("Expected a RecallPolicy")
        if any(not _accepts_keyword(a.propose, "recall_policy") for _, a in members):
            raise TypeError("All agents must support recall_policy")
        proposal_options["recall_policy"] = recall_policy
        selected_round = recall_policy.episode_round
        if (
            require_current_sources
            and recall_policy.require_unique
            and any(
                not isinstance(agent, Agent) or not isinstance(agent.brain, Brain)
                for _, agent in members
            )
        ):
            raise TypeError("Checking unique candidates requires Agent and Brain storage")
        if (
            require_current_sources
            and selected_round is not None
            and any(not isinstance(agent.brain, Brain) for _, agent in members)
        ):
            raise TypeError("Checking a selected source round requires Brain storage")
    if round_id is not None:
        for _, agent in members:
            if not _accepts_keyword(agent.learn, "round_id") or not callable(
                getattr(agent, "episode_for_round", None)
            ):
                raise TypeError("Storage must support round IDs")
            if agent.episode_for_round(round_id) is not None:
                raise ValueError("A participant already recorded this round")

    sequence = 0

    def emit(stage, **fields):
        nonlocal sequence
        if observe is not None:
            sequence += 1
            observe({"seq": sequence, "stage": stage, **fields})

    emit("task", text=task)
    proposals = {}
    sources = {}
    lookups = {}
    history_cache = {}
    selected_receipts = {}
    unique_candidates = {}
    saved = {}

    def candidate_set(name, agent):
        # Do not repeat application predicates. Even a new same-kind record
        # that the predicate might reject invalidates this conservative check.
        rows = agent.brain._candidate_rows(
            agent._proposal_kinds(recall_policy),
            _round_key(selected_round) if selected_round is not None else None,
            identities_only=True,
        )
        return [row for row in rows if not (row[1] == "episode" and row[0] == saved.get(name))]

    def check_sources():
        # Proposals arrive one at a time. Only previously reported IDs can
        # be checked while later participants are still preparing to speak.
        if require_current_sources:
            before = _store_versions(members) if history_rosters is not None else None
            citations = {}
            for name, agent in members:
                if name not in sources:
                    continue
                ids = tuple(ref["id"] for ref in sources[name])
                if agent.brain.sources_current(ids) is not True:
                    raise StaleProposal("Proposal sources could not be confirmed")
                if name in unique_candidates and (
                    len(ids) != 1
                    or not any(row[0] == ids[0] for row in unique_candidates[name])
                    or candidate_set(name, agent) != unique_candidates[name]
                ):
                    raise StaleProposal("Unique proposal candidates changed")
                if history_rosters is not None or selected_round is not None:
                    try:
                        rounds = agent.brain._source_rounds(ids)
                    except ValueError:
                        raise StaleProposal("Untracked source round") from None
                    # A different round can have identical text and pass graph verification.
                    if (
                        recall_policy is not None
                        and recall_policy.require_episode
                        and not rounds
                    ):
                        raise StaleProposal("Proposal omitted the required episode")
                    if selected_round is not None and rounds - {selected_round}:
                        raise StaleProposal("Proposal cites a different round")
                    for key in rounds:
                        citations.setdefault(key, set()).add(name)
            if (
                history_rosters is not None
                and _verify_graph(
                    members, before, citations, history_rosters, history_cache=history_cache
                )
                is None
            ):
                raise StaleProposal("Proposal history could not be confirmed")

    def publish_reply(stage, **fields):
        # Evidence may change while a model is responding or while the
        # observer handles its reply. Check both boundaries when streaming.
        check_sources()
        if observe is not None:
            emit(stage, **fields)
            check_sources()

    def collect_proposal(name, agent):
        if not _accepts_keyword(agent.propose, "on_recall"):
            return agent.propose(task, **proposal_options)

        def record_recall(hits):
            if not active:
                raise ValueError("Recall reports must arrive during the proposal")
            # Capture before observers or skills can perform another lookup.
            # Custom proposals may report several batches or no lookup at all.
            if (
                isinstance(agent, Agent)
                and getattr(agent.propose, "__func__", None) is Agent.propose
                and getattr(agent.recall, "__func__", None) is Agent.recall
                and getattr(agent.brain.recall, "__func__", None) is Brain.recall
            ):
                backend = _known_backend(agent.brain.last_retrieval)
                if backend is not None:
                    lookups[name] = (backend, agent.brain._last_reinforced)
            refs = proposal_references(hits)
            if selected_round is not None and isinstance(getattr(agent, "brain", None), Brain):
                local_id = agent.brain.episode_for_round(selected_round)
                if any(ref["id"] == local_id for ref in refs):
                    selected_receipts[name] = (local_id, selected_round.hex)
            sources.setdefault(name, []).extend(refs)
            emit("recall", agent=name, hits=[ref.copy() for ref in refs])
            check_sources()

        def check_proposal_sources():
            if not active or name not in sources:
                raise StaleProposal("Missing active proposal recall report")
            check_sources()

        failed = False

        def guarded(callback):
            # A custom proposal may catch a callback exception and still return.
            # Never publish its result after a failed source checkpoint.
            def invoke(*args, **kwargs):
                nonlocal failed
                if failed:
                    raise StaleProposal("A proposal checkpoint already failed")
                try:
                    return callback(*args, **kwargs)
                except Exception:
                    failed = True
                    raise

            return invoke if require_current_sources else callback

        options = proposal_options.copy()
        if require_current_sources:
            for checkpoint in ("before_skill", "before_respond"):
                if _accepts_keyword(agent.propose, checkpoint):
                    options[checkpoint] = guarded(check_proposal_sources)
        active = True
        try:
            proposal = agent.propose(task, on_recall=guarded(record_recall), **options)
            if failed:
                raise StaleProposal("Proposal returned after a failed checkpoint")
            return proposal
        finally:
            active = False

    for name, agent in members:
        if (
            require_current_sources
            and recall_policy is not None
            and recall_policy.require_unique
        ):
            unique_candidates[name] = candidate_set(name, agent)
        proposals[name] = _plain_text(collect_proposal(name, agent), "council propose")
        if require_current_sources and name not in sources:
            raise StaleProposal("Missing proposal recall report")
        publish_reply("propose", agent=name, text=proposals[name])
    critiques: dict[str, list[str]] = {name: [] for name in proposals}
    for name, critic in members:
        for author, proposal in proposals.items():
            if author != name:
                review = critic.ask(
                    "critique", task, f"Identify a weakness in {author}'s proposal.", proposal
                )
                review = _plain_text(review, "council critique")
                critiques[author].append(f"{name}: {review}")
                publish_reply("critique", agent=name, target=author, text=review)

    finals = {}
    for name, agent in members:
        revision = agent.ask(
            "revise",
            task,
            "Revise your proposal and explain what changed.",
            proposals[name],
            *critiques[name],
        )
        finals[name] = _plain_text(revision, "council revise")
        publish_reply("revise", agent=name, text=finals[name])
    decision = arbitrate(
        "synthesize", f"{task}\nGive a decision and preserve dissent.\n" + json.dumps(finals)
    )
    synthesis = _plain_text(decision, "council synthesize")
    check_sources()
    emit("synthesize", text=synthesis)
    for name, agent in members:
        check_sources()
        episode = {
            "task": task,
            "my_final": finals[name],
            "critiques_received": critiques[name],
            "synthesis": synthesis,
        }
        text = json.dumps(episode, ensure_ascii=False)
        options = {}
        if name in sources and _accepts_keyword(agent.learn, "meta"):
            options["meta"] = {"proposal_sources": [ref.copy() for ref in sources[name]]}
            if name in lookups:
                backend, reinforced = lookups[name]
                options["meta"].update(proposal_backend=backend, proposal_reinforced=reinforced)
            if name in selected_receipts:
                options["meta"]["selected_receipt"] = selected_receipts[name]
        if round_id is not None:
            options["round_id"] = round_id
        saved[name] = agent.learn(text, kind="episode", **options)
        if type(saved[name]) is not int or not 0 < saved[name] < 2**63:
            raise ValueError("Expected a local episode ID from storage")
        if round_id is not None and agent.episode_for_round(round_id) != saved[name]:
            raise ValueError("Storage did not confirm the round")
        if on_episode is not None:
            on_episode(name, saved[name])
    check_sources()
    emit("saved", episodes=saved.copy())
    if observe is not None:
        check_sources()
    return {
        "proposals": proposals,
        "critiques": critiques,
        "finals": finals,
        "synthesis": synthesis,
        "episodes": saved,
    }
