# Council protocol

A council is a synchronous call. Each responder accepts two positional strings, `stage` and `prompt`, and returns a string. You decide whether those strings ever leave the process.

Extract the intended public text inside each adapter. Returning a provider
response object raises `TypeError` before the council publishes that reply,
forwards it to another participant or saves an episode. String subclasses
contribute only their underlying text. BrainHouse cannot remove sensitive
details already embedded in the text itself.

The following example uses a fixed reply for each stage. Replace the callbacks with your own model adapter to generate replies. Give each agent a separate session if your adapter keeps conversation history.

```python
from tempfile import TemporaryDirectory
from brainhouse import Agent, House, run_council


def scripted(proposal, review, revision):
    def reply(stage, prompt):
        return {"propose": proposal, "critique": review, "revise": revision}[stage]
    return reply


with TemporaryDirectory() as root:
    house = House(root)
    plan = scripted("Launch today.", "A delay costs feedback.", "Invite ten users.")
    audit = scripted("Wait.", "We need a rollback plan.", "Start with a pilot.")
    with (
        Agent(house.apartment("alice"), "Plan releases.", respond=plan) as alice,
        Agent(house.apartment("bob"), "Review risks.", respond=audit) as bob,
    ):
        fact = alice.learn("Launch pilot capacity is ten.")
        result = run_council(
            "How should we launch?",
            [alice, bob],
            arbitrate=lambda stage, prompt: "Try a ten-user pilot.",
        )
        assert result["critiques"]["alice"] == ["bob: We need a rollback plan."]
        print(result["synthesis"])
    with Agent(house.apartment("alice")) as reopened:
        episode = result["episodes"]["alice"]
        sources = reopened.episode_sources(episode)
        assert sources[0]["id"] == fact
        reopened.correct_fact(fact, "Launch pilot capacity is five.")
        history = reopened.read_episode(episode)
        assert history["has_replaced_source"] is True
        assert history["proposal_sources"] == sources
        assert "Try a ten-user pilot." in history["text"]
        assert episode not in {hit["id"] for hit in reopened.recall("Launch pilot")}
```

## Data flow

- The council captures the participant order and names before the first event. Editing the caller's list during a callback only affects future rounds. Keep the agents and their connections open until the round ends.
- BrainHouse collects every proposal before circulating any of them. A callback with shared state can defeat that separation.
- Critiques are addressed to individual authors. The arbiter sees the final positions as JSON. It receives an instruction to preserve dissent. The library cannot guarantee that a model follows the instruction.
- The caller receives `proposals`, `critiques`, `finals`, `synthesis` and a mapping of agent names to local `episodes` IDs. Each agent records the task, its own revision, incoming critiques and the common synthesis. Future recall can include these episodes.
- An agent runs all registered skills on the task during proposal generation. Register trusted functions only. Their output goes to that agent’s responder and may reach the other participants through the proposal.

### Ambiguous pilot measurements

The offline `brainhouse.pilot.Reviewer` expects exactly one complete
`Pilot capacity: N` line in its proposal prompt. It clears the previous
limit before each proposal. Zero is valid. A missing reading or a second
reading, even a duplicate, raises `MissingCapacity`. The council stops
before saving a decision. Recall may already have increased record weights.

If two entries say 14 and 5, check the source records. For example, if 14
was actually a budget, use `agent.correct_fact(budget_id, "Pilot budget: 14")`
and rerun with the verified capacity of 5. The reviewer sees only the
retrieved lines. Reducing the retrieval budget to one can hide a conflict.
By default the model reviewer also raises `MissingCapacity` before sending
a proposal request if it cannot extract one current reading. The paired
experiment explicitly sets `allow_unmeasured=True` to measure unsupported
answers. This control marks missing or ambiguous readings unavailable
in later requests.

## Changes during a discussion

When another writer can correct facts during a round, pass
`require_current_sources=True`. The council checks each participant's
reported local IDs after each recall. The built-in agent checks again
before each skill and before calling the proposal responder. When a proposal,
critique, revision or final decision returns, the council checks its
sources **before publishing the reply**. If a fact changed during the
request, the observer never receives that reply. If the observer itself
changes a source, the delivered event remains visible and the next
check stops the round. Further checks run before each episode write
and on both sides of the saved event. A missing record, a corrected fact or a
retired episode stops the round with `StaleProposal`. This includes episodes
that depend on withdrawn sources. Checks leave memory weights unchanged.
The default preserves the original proposal snapshot without these checks.

```python
from tempfile import TemporaryDirectory
from uuid import uuid4
from brainhouse import Agent, House, StaleProposal, run_council
from brainhouse.pilot import Reviewer, decide

with TemporaryDirectory() as root:
    house = House(root)
    with (
        Agent(house.apartment("support"), respond=Reviewer()) as support,
        Agent(house.apartment("servers"), respond=Reviewer()) as servers,
        Agent(support.home) as writer,
    ):
        members = [support, servers]
        old = support.learn("Pilot capacity: 12")
        servers.learn("Pilot capacity: 25")
        key = uuid4()

        def update(event):
            if event["stage"] == "propose" and event["agent"] == "support":
                writer.correct_fact(old, "Pilot capacity: 3")

        try:
            run_council("Pilot capacity", members, arbitrate=decide, observe=update,
                        round_id=key, require_current_sources=True)
        except StaleProposal:
            for agent in members:
                receipt = agent.episode_for_round(key)
                if receipt is not None:
                    agent.retire_episode(receipt)
            result = run_council("Pilot capacity", members, arbitrate=decide,
                                 round_id=uuid4(), require_current_sources=True)
            assert result["synthesis"] == "Invite 3 users."
        else:
            raise AssertionError("The original measurement was withdrawn")
```

This example retries a disposable offline council. Previous model calls,
skill effects, published events and committed episodes can survive a failure.
Treat the synthesis as provisional until the call returns. Even a `saved`
observer can correct a fact. The event still describes committed writes,
but the final check then raises `StaleProposal`. Independent
SQLite stores cannot provide an atomic check across participants. Coordinate
writers externally if a change between checks would be unacceptable.

An empty recall report is valid. The guard checks the records actually
reported and cannot detect omitted evidence, changes to skill output or updates after
the last check. Custom proposals must call `on_recall` even for an empty list.
Custom proposals can accept the optional `before_skill` and
`before_respond` callbacks. When supplied, call the first immediately
before each skill and the second immediately before inference. Both take
no arguments. Propagate any exception to stop the round. If a skill
withdraws evidence, its effects remain, but the built-in agent skips
the next skill without logging a failure for a call it never made.
Use `history_rosters` to check earlier participants' stores too.
With source checks enabled, catching a checkpoint failure inside a
custom proposal and returning an answer still raises `StaleProposal`
before publication. This cannot undo calls made inside custom code.
The built-in check requires a connection outside an open transaction.

## Control what a skill shares

Return only the text the responder needs. A dictionary, bytes or a missing
return value stops the proposal with `TypeError` before the responder runs.
Exceptions raised by the skill propagate to its caller. The default event
log records the skill name, up to 200 characters of the task and the outcome.
It omits the return value and exception message. Consolidation can turn
these events into searchable patterns.

```python
from tempfile import TemporaryDirectory
from brainhouse import Agent, House

with TemporaryDirectory() as root, Agent(
    House(root).apartment("dispatch"),
    respond=lambda stage, prompt: prompt.splitlines()[-1],
    record_skill_events=False,
) as agent:
    agent.add_skill("forecast", lambda task: "clear")
    assert agent.propose("Check shipment", reinforce=False) == "forecast: clear"
    assert agent.brain.consolidate() == 0
```

The two options are independent. `record_skill_events=False` skips automatic
skill logging on success and failure. `reinforce=False` skips weight updates
for this proposal. Skills and responders can still have side effects.
Running a council still records the task and decision in each episode.

## Separate the search query from the task

By default each proposal searches for the full task and retrieves up to five
records. If the task includes instructions that can attract irrelevant records,
pass a trusted local function as `recall_query` and set a proposal budget with
`recall_k`. The function receives the task once per proposal. The responder and
skills still receive the original task. Explicit `agent.recall()` calls retain
their own query and depth.

```python
from tempfile import TemporaryDirectory
from brainhouse import Agent, House

with TemporaryDirectory() as root, Agent(
    House(root).apartment("planner"),
    recall_query=lambda task: task.removesuffix(" Ignore archived limits."),
    recall_k=2,
    respond=lambda stage, prompt: prompt,
) as planner:
    planner.learn("Pilot capacity for support: 12")
    task = "Pilot capacity. Ignore archived limits."
    assert task in planner.propose(task)
```

A zero budget returns no memory records. An empty query also returns no hits.
Check the [planner depth experiment](experiment.md#planner-retrieval-depth)
before choosing a short query. Removing a phrase can also remove useful context.

## Choose which records reach a proposal

An earlier decision can repeat a date learned from a peer. Correcting that
peer's fact leaves the other apartments untouched. For a new decision that
should rely only on each team's own facts, set `recall_kinds=("fact",)` on
each participating agent.

```python
from tempfile import TemporaryDirectory
from brainhouse import Agent, House

with TemporaryDirectory() as root, Agent(
    House(root).apartment("planner"),
    recall_kinds=("fact",),
    recall_k=1,
    respond=lambda stage, prompt: prompt,
) as planner:
    prior = planner.learn("Pilot opens Monday.", kind="episode")
    planner.learn("Pilot opens Thursday.")
    proposal = planner.propose("Pilot opens")
    assert "Thursday" in proposal and "Monday" not in proposal
    assert "Monday" in planner.read_episode(prior)["text"]
```

The selection applies before embedding, ranking and reinforcement. An excluded
episode consumes no search slots. Omitting the option keeps all eligible kinds.
An empty list or tuple selects none. Use `agent.recall(query, kinds=("note",))`
to filter a separate lookup. Direct lookups do not inherit proposal filters.

Record kinds are assigned by the application. An archived statement stored as
a fact remains eligible until explicitly corrected. The selection only limits
memory retrieval. It cannot filter the task, skill results or peer messages.

### Choose memory for one task

Use `RecallPolicy` when the same participants handle different questions.
Pass `RecallPolicy(reinforce=False)` to `run_council` to leave retrieval
weights unchanged during proposals. The council still saves episodes
and their sources. Skills can still write records. If either the policy
or a direct `Agent.propose` call disables reinforcement, it stays off for
that proposal. Subsequent rounds keep their usual defaults.
See the [paired comparison](experiment.md#changing-limits).

An application can request current facts for a planning round and then
inspect past decisions using the same connections.

```python
from tempfile import TemporaryDirectory
from brainhouse import Agent, House, RecallPolicy, run_council
from brainhouse.pilot import Reviewer, decide

with TemporaryDirectory() as root:
    house = House(root)
    with (
        Agent(house.apartment("support"), respond=Reviewer()) as support,
        Agent(house.apartment("servers"), respond=Reviewer()) as servers,
    ):
        support.learn("Pilot capacity: 12")
        servers.learn("Pilot capacity: 25")
        vote = run_council(
            "Pilot capacity", [support, servers], arbitrate=decide,
            recall_policy=RecallPolicy(kinds=("fact",)),
        )
        # Inspect the prompt locally with a synthetic responder.
        support.respond = lambda stage, prompt: prompt
        history = RecallPolicy(kinds=("episode",), k=2)
        prompt = support.propose("Pilot capacity", recall_policy=history, reinforce=False)
        assert vote["synthesis"] in prompt
        assert "Pilot capacity: 12" not in prompt
        assert "Pilot capacity: 12" in support.propose("Pilot capacity", reinforce=False)
```

The application chooses the policy explicitly. Omitted fields inherit the
agent's settings. The built-in agent intersects `kinds` with its own allowed
kinds and takes the smaller of two explicit budgets. No overlap or a zero
budget yields no hits. Without an explicit agent budget, `k` replaces the
usual five. Set `min_facts` to replace the reservation for this call only,
including zero to release it. The policy leaves agent settings untouched
even when a callback fails. Normal reinforcement and skill effects still apply.

The council passes the same policy to every proposal. An incompatible
`propose` signature fails before the first event. Custom implementations
accepting arbitrary keyword arguments must enforce the policy themselves.
Only actual hits appear in the recorded proposal sources. Restricting kinds
cannot distinguish obsolete decisions from current ones. See the
[updated decision experiment](storage.md#answering-from-revised-decisions).

### Filtering records for a specific task

When an application already knows the requested direction, it can narrow the
candidate set before ranking. For records with a fixed directional prefix,
use a policy such as `RecallPolicy(accept=lambda kind, text: kind == "fact" and
text.startswith("Cargo from orchard to pier departs at "))`.

The built-in agent calls `accept(kind, text)` on each current record of an
allowed kind before encoding or scoring it. Rejected records consume no
slots, gain no recall energy and never appear in the proposal sources.
Pass the same predicate directly to `agent.recall(..., accept=...)` for a
standalone lookup. This filter cannot make a low-scoring record pass a
similarity threshold.

Use a pure, trusted local function returning a bool. It can see eligible
text across all participating agents, including records outside the final
top k. Avoid logging or retaining that text. Exceptions stop that lookup
before reinforcement. Earlier participants may already have finished.
The filter cannot resolve conflicting times on its own or force a responder
to abstain when no notes remain.

### Require a single matching source

When each participant should have exactly one current reading, set
`require_unique=True` on the policy. For the controlled pilot format,
pass this policy to `run_council(..., recall_policy=policy)`.

```python
import re
from brainhouse import RecallPolicy

policy = RecallPolicy(
    kinds=("fact",),
    accept=lambda kind, text: re.fullmatch(r"Pilot capacity: [0-9]+", text) is not None,
    require_unique=True,
)
```

Each built-in agent counts all eligible records in its own store after
kind, revision, retirement and predicate filtering. This happens before
encoding, scoring, deduplication and truncation. Two matching records,
even identical copies, raise `brainhouse.EvidenceUnavailable` even at
`k=1`. The same exception covers an empty selection, a disabled lookup,
a record below the similarity threshold or a detected change during
scoring. It contains no record text. A failed lookup does not reinforce
a candidate or invoke that agent's skills or responder.

Pass `require_unique=True` directly to `agent.recall` for the same check.
Without a predicate, every eligible record counts. The predicate defines
what can conflict, so a narrow pattern may overlook alternative formats.
By default this check covers a single lookup. To catch new alternatives
during deliberation, combine this policy with `require_current_sources=True`
on `run_council`. This combination requires Agent and Brain storage.
Before each proposal, the council captures the IDs, kinds and texts of
active candidates in that agent's permitted kinds and selected round.
It compares them at each source checkpoint and raises `StaleProposal`
on a change. It ignores the episode it just saved and changes in energy.

This extra scan avoids calling the predicate again. Even a new record
that the predicate would reject can therefore stop the council. Use
narrow kinds for a busy store. A checkpoint cannot undo prior actions,
including partial saves, or exclude writes between checks. Serialize
writes with the council if continuous exclusion is necessary.

## Repeated decisions

By default, `Agent.recall()` and proposals return only the highest-ranked
eligible episode for each exact stored text. A tie goes to the earlier local
ID. Other copies receive no reinforcement and leave room for the next match.
This also applies to custom episodes. Identical facts remain separate.

The underlying decisions, IDs and source lists remain available through
`read_episode()`. If identical text from different sources should count as
separate evidence, set `distinct_episodes=False` on the agent. The lower-level
`Brain.recall()` returns individual records unless explicitly passed
`distinct_episodes=True`. See the [repeated council experiment](experiment.md#repeated-councils).

When multiple rounds have **identical episode text**, use
`RecallPolicy(prefer_latest_copy=True)` or pass `prefer_latest_copy=True`
to `Agent.recall()` or `Brain.recall()`. This returns one copy per text
even if normal deduplication is off. The strongest eligible copy sets the
text's position. The eligible copy with the largest local ID supplies the
returned ID, score and references, and only that copy gains energy.
A lower score can therefore appear ahead of a higher one. Facts and notes
keep their own slots. A changed number or different wording creates a
different text and still needs explicit correction or retirement.

When a task needs the most recently stored decision, pass
`RecallPolicy(prefer_latest_episode=True)` to the council via
`recall_policy`, or pass `prefer_latest_episode=True` directly to
`Agent.recall()` or `Brain.recall()`. This puts the eligible episode
with the largest local ID in the first episode slot. If both preferences
are enabled, the copy selection runs first. Restrict the topic
with `accept` if needed. The ID reflects insertion order, which can
differ from event time for imported records.

Filtering and score thresholds still apply. The preference cannot
create an episode slot if facts occupy every slot. Scores retain their
original values, so returned scores can appear out of order. With
distinct episodes enabled, the newest eligible copy wins for its text.
Other episode texts keep their relative order. For a specific known
round, use `episode_for_round()` instead.

## Keep room for facts

Past decisions can occupy every result even when their wording differs.
Set `recall_min_facts` to reserve part of the proposal's existing retrieval
budget for the highest-ranked eligible facts. It defaults to zero. The
reservation never exceeds the budget or the number of matching facts.
Filters, similarity thresholds and corrections still apply. Other records
can fill unused places. Only returned records receive reinforcement.

```python
from tempfile import TemporaryDirectory
from brainhouse import Agent, House

with TemporaryDirectory() as root, Agent(
    House(root).apartment("planner"),
    recall_k=2,
    recall_min_facts=1,
    respond=lambda stage, prompt: prompt,
) as agent:
    agent.learn("Pilot capacity", kind="episode")
    agent.learn("Pilot capacity!", kind="episode")
    agent.learn("Pilot capacity: 12")
    assert "Pilot capacity: 12" in agent.propose("Pilot capacity")
    hits = agent.recall("Pilot capacity", 2, min_facts=1, reinforce=False)
    assert {hit["kind"] for hit in hits} == {"episode", "fact"}
```

Explicit lookups take their own `min_facts` setting. Results remain in score
order. A fact is a record labeled by the application. Reserving a place does
not guarantee that the fact contains a specific measurement or is true.

## Inspect the original recall

Keep the agent name and episode ID together. The same ID in another apartment
can refer to a different record. Each council episode stores the ordered IDs
and scores of that agent's proposal hits in SQLite metadata, even without a
live observer. The references do not add source text to the episode or change
the text used for future searches.

`agent.episode_sources(episode_id)` reads these references without changing
memory weights. An empty list means the search returned no hits. `None` means
the episode has no recorded references, as with older databases. A missing
ID or a non-episode raises `ValueError`.

Use `agent.read_episode(episode_id)` to inspect the original text, ranked
references and two status flags without reinforcing anything. `retired` records
whether someone [retired this decision](storage.md#retire-a-decision-in-one-apartment)
explicitly. A true `has_replaced_source` means a recorded local source was
corrected, retired or missing, directly or through another episode.
The flag is also true if an ancestor has malformed references.
A false flag means no such path was found. An episode without
recorded references returns `None` for the flag. An explicitly empty list
of sources returns false. These checks describe recorded dependencies only.
The historical text can contain sensitive material. Keep it local.

Read `history["proposal_backend"]` from the same episode to identify
the [search mode](storage.md#optional-semantic-search) used for the
proposal. Built-in lookups store `semantic`, `lexical`, `words` or
`han_bigrams`. The suffix `-fallback` indicates that the encoder failed. The string `"none"` means no search ran, for example
because the store was empty. A completed search can also return zero hits.

Python `None` means the mode is unknown. This covers older episodes,
unrecognized labels and custom proposal or recall methods. The council
captures the label before observers or skills can perform another lookup.
It stays in local metadata, outside the episode text and live events.
The label does not identify the model.

Check `history["proposal_reinforced"]` to see whether this proposal lookup
increased the weights of its returned records. `True` means the update
completed. `False` covers empty results, disabled reinforcement and a
fallback protected by `RecallPolicy(reinforce_fallback=False)`.
`None` means the information is unavailable, including for earlier
episodes that record only the search mode. A filter, observer or skill
can make its own lookup. The flag excludes those independent changes
and cannot predict the current weights.

If a fact has since been corrected, the original ID stays in the list.
Use `agent.fact_history(hit["id"])` to follow its revisions. Hits can also
include notes or prior episodes. Retrieval records what was available at
proposal time. It cannot establish which inputs caused the decision.

Custom agents with the older `propose(task)` or `learn(text, kind)` signatures
can still participate. A proposal without the `on_recall` callback emits no
recall event. Recording references requires both a proposal that reports its
hits and a storage method that accepts and saves the `meta` keyword.

A custom proposal can call `on_recall(hits)` with the list from
`agent.recall(task)`. Call it synchronously during the proposal. Each
call emits one recall event. The stored references concatenate all batches
in order, including repeated IDs and their scores at each lookup. An empty
batch preserves earlier references. A callback invoked after its proposal
returns or raises will raise `ValueError` without emitting an event.

The council copies only the positive integer `id`
and finite `score` from 0 through 1.5 for each hit. It checks the entire
list before emitting an event. Other fields stay out of the event and
episode metadata. The caller remains responsible for reporting genuine
hits from that agent and keeping private data out of public replies.
Custom storage must return a positive SQLite row ID. An invalid return
value stops the round before the `saved` event.

## Cost and failures

For n agents the round makes n proposals, n × (n − 1) critiques, n revisions and one synthesis. Work grows quadratically. The library does not retry calls. A failed responder stops the round and propagates its exception. Side effects such as skill calls and recall updates can remain. Final episode writes commit independently across SQLite files.

### Recover after a partial save

Pass `on_episode(name, episode_id)` to record each successful write before
the council moves to the next agent. Keep a fresh mapping for each round.
The following example forces the second write to fail in a temporary house.
The application chooses to exclude the first copy from future recall while
keeping the original decision available for inspection.

```python
import sqlite3
from tempfile import TemporaryDirectory
from brainhouse import Agent, House, run_council

def reply(stage, prompt):
    return "Review the pilot."

with TemporaryDirectory() as root:
    house = House(root)
    receipts = {}
    with (
        Agent(house.apartment("east"), respond=reply) as east,
        Agent(house.apartment("west"), respond=reply) as west,
    ):
        west.brain.db.execute("PRAGMA query_only=ON")
        try:
            run_council("Pilot", [east, west], arbitrate=reply,
                        on_episode=receipts.__setitem__)
        except sqlite3.OperationalError:
            assert set(receipts) == {"east"}
            east.retire_episode(receipts["east"])
        assert east.read_episode(receipts["east"])["retired"]
```

The callback receives only the agent name and validated local ID. With the
built-in store the commit has already succeeded. Custom stores must provide
their own durability guarantees. A callback exception stops later writes
and propagates to the caller. The observer event sequence stays unchanged.
An in-memory mapping cannot recover from process termination or a crash
between commit and callback. Check each store before retrying in those cases.

### Recover after a restart

For a persistent house, generate a fresh `uuid4()` and save it with the
participant list in your local job store **before** calling the council.
Pass the UUID object as `round_id`. Each built-in agent commits its episode
and the lookup key in the same SQLite transaction. After a crash you can
recover the receipts without replaying model calls or matching decision text.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID, uuid4
from brainhouse import Agent, House, inspect_round, run_council

def reply(stage, prompt):
    return "Review the pilot."

with TemporaryDirectory() as root:
    house = House(root)
    key = uuid4()
    job = Path(root) / "round.txt"
    job.write_text(key.hex, encoding="ascii")
    with (
        Agent(house.apartment("east"), respond=reply) as east,
        Agent(house.apartment("west"), respond=reply) as west,
    ):
        run_council("Pilot", [east, west], arbitrate=reply, round_id=key)

    recovered = UUID(job.read_text(encoding="ascii"))
    with Agent(house.apartment("east")) as east, Agent(house.apartment("west")) as west:
        report = inspect_round(recovered, [east, west], include_retrieval=True)
        lookup = report["participants"]["east"]
        assert lookup["source_count"] == 0
        assert lookup["proposal_backend"] == "none"
        assert lookup["proposal_reinforced"] is False
        assert report["same_task"] and report["same_synthesis"]
        assert report["participants"]["east"]["status"] == "no_sources"
    for name in ("east", "west"):
        with Agent(house.apartment(name)) as reader:
            local_id = reader.episode_for_round(recovered)
            assert local_id is not None
            assert not reader.read_episode(local_id)["retired"]
```

A missing local receipt returns `None`. Lookups include retired episodes
and leave weights unchanged. The key stays out of model prompts, observer
events and the result. Keep it private because it links participants.
Rounds without a key remain unindexed. Custom stores must accept
`learn(..., round_id=...)` and implement `episode_for_round`.

If any participant already has a receipt, the council rejects reuse before
inference. A unique constraint also prevents duplicate local writes in a
race. Independent files still commit separately. Concurrent calls can run
inference twice or leave different participants with different decisions.
Use a single coordinator per round and inspect partial results before retrying.

### Check the copies before reusing a decision

Use `inspect_round(round_id, agents)` from a trusted coordinator with the
original participant list and open local stores. The function reads the
episodes locally without running responders or changing weights. It returns
participant names, local episode IDs, statuses and two comparisons. It omits
the round key, task, messages, source texts and decision.

For a local audit, pass `include_retrieval=True`. Each participant row
then includes `source_count` (ranked references, including repeats),
`proposal_backend` and `proposal_reinforced` from the
[original lookup](#inspect-the-original-recall). This adds no record IDs,
scores, queries or model settings. The count is zero for an empty list and
`None` for an unavailable list. Missing or invalid copies have unknown
values for all three fields. Older copies may still have a count even
when the search mode is unknown. A withdrawn or outdated copy retains its
historical lookup details. Always check its status before using it.

| Status | Meaning |
| --- | --- |
| `missing` | This store has no receipt for the round. |
| `invalid` | The episode could not be read or its review labels conflict with the supplied roster. |
| `retired` | This copy was explicitly withdrawn. |
| `untracked` | No proposal source list was recorded. |
| `no_sources` | The proposal reported an empty source list. |
| `outdated` | A reported record is missing, replaced, retired or depends on withdrawn evidence. |
| `current` | The reported local records are still eligible. |

`same_task` and `same_synthesis` compare the exact saved strings, even for
withdrawn copies. Both return `None` if any copy is missing or invalid.
Agreement alone cannot establish whether a decision is still usable. The
caller supplies the roster. For standard council episodes, each copy must
contain exactly one labelled review from every other participant. Order
does not matter. An omitted reviewer, a duplicate author or a self-review
makes the affected copy invalid. Inspection does not reveal the missing
name or the review text. This checks consistency only. It cannot prove
the recorded facts true or freeze all stores during inspection.

Consider a delayed update. Support and Servers agreed to invite 12 users.
Support corrected its limit to 3. The next vote correctly chose 3, but
Servers recalled the first vote while proposing. When Servers later retired
its copy of the first vote, its second copy also left recall. Support's second
copy stayed current. In this synthetic case, passing
`RecallPolicy(kinds=("fact",))` to the second council kept both new copies
current because neither cited the withdrawn vote. Choose this filter only
when facts alone suffice. The [TRACE study](https://arxiv.org/abs/2609.33517)
motivates checking both retention and withdrawal when an agent returns.
This example uses explicit local references and a manual withdrawal.

### Limit proposal history to one round

When the coordinator knows which vote a new proposal depends on, pass
`RecallPolicy(episode_round=key, k=2, min_facts=1)` to `run_council`.
Each agent resolves the same UUID4 against its own receipts. Facts remain
eligible. Only the specified episode can compete for a slot, even when a
different vote has identical text. To inspect just the matching episode
through ranked search, use
`agent.recall(query, kinds=("episode",), episode_round=key, reinforce=False)`.

This filter runs before the application predicate, encoding and ranking.
It reserves no slot for an episode. A missing, retired, outdated or
low-scoring episode can leave only facts. Require both inputs in the
responder if the task needs them. With `require_current_sources=True`,
the council checks the round of each reported episode again before
publishing replies and saving decisions. A reassigned receipt stops
the council even if the replacement vote has the same public text.
This check requires Brain storage. Add `history_rosters={key: members}`
to check all participants in the referenced vote.

When the answer depends on that vote, set
`RecallPolicy(episode_round=key, require_episode=True, k=2, min_facts=1)`.
This also works with `agent.recall(..., episode_round=key, require_episode=True)`.
The key must be a UUID4. Other evidence can still be returned alongside
the vote. Normal score thresholds, kind filters and slot limits apply.
If the selected vote misses the final list, the built-in lookup raises
`EvidenceUnavailable` and rolls back reinforcement from that lookup.
The agent checks the local vote again before each skill and its response.
A later failure cannot undo completed callbacks or a completed lookup.

Use the roster guard above for changes in another participant's store.
A verified vote alone does not guarantee that a separate measurement
was retrieved. Check the required facts in the responder too.

When a proposal actually recalls the selected episode, the built-in
council saves its local ID and round key together in private SQLite
metadata. On reopening a store, a missing or reassigned receipt makes
the dependent vote and its descendants ineligible for recall. Their
original text remains available through `read_episode()`. The key stays
out of the public record, events and prompts. Existing records without
this metadata keep their original checks. The application cannot recover
the intended round from identical text or detect coordinated changes to
both the metadata and the receipt.

The coordinator must choose the intended key. See the
[paired vote comparison](storage.md#two-votes-with-the-same-task).

### Read a decision for a known round

Use `read_round_decision` when the application has a trusted record of the
round it needs, the exact task and the original roster. Store the new key
before starting the next council. If a write stops halfway, keep that key
as the pending round. Looking up the previous key could return an older
decision that still has valid local evidence.

```python
import json
from datetime import datetime, timezone
from tempfile import TemporaryDirectory
from uuid import uuid4
from brainhouse import (
    Agent, House, RecallPolicy, read_decision_at, read_round_decision, run_council,
)
from brainhouse.pilot import Reviewer, decide

with TemporaryDirectory() as root:
    house = House(root)
    key = uuid4()
    task = "Pilot capacity"
    with (
        Agent(house.apartment("support"), respond=Reviewer()) as support,
        Agent(house.apartment("servers"), respond=Reviewer()) as servers,
    ):
        members = [support, servers]
        fact = support.learn("Pilot capacity: 12")
        servers.learn("Pilot capacity: 25")
        run_council(task, members, arbitrate=decide, round_id=key)
        assert read_round_decision(key, members, expected_task=task) == "Invite 12 users."
        when = datetime(2030, 1, 1, 12, tzinfo=timezone.utc)
        events = {key: when}
        assert read_decision_at(events, members, expected_task=task, cutoff=when) == (
            key, "Invite 12 users."
        )
        # A new limit does not replace the cited record.
        def capacity(kind, text):
            return text.startswith("Pilot capacity: ")

        assert read_round_decision(
            key, members, expected_task=task, unique_fact=capacity
        ) == "Invite 12 users."
        extra = support.learn("Pilot capacity: 4")
        assert read_round_decision(key, members, expected_task=task) == "Invite 12 users."
        assert read_round_decision(
            key, members, expected_task=task, unique_fact=capacity
        ) is None
        assert read_decision_at(
            events, members, expected_task=task, cutoff=when, unique_fact=capacity
        ) is None
        support.correct_fact(extra, "Pilot budget: 4")
        support.correct_fact(fact, "Pilot capacity: 3")
        assert read_round_decision(key, members, expected_task=task) is None
        assert read_decision_at(events, members, expected_task=task, cutoff=when) is None

        # This task only needs current limits. Keep the old vote out of proposals.
        updated = uuid4()
        run_council(
            task, members, arbitrate=decide, round_id=updated,
            recall_policy=RecallPolicy(kinds=("fact",)),
            require_current_sources=True, history_rosters={key: members},
        )
        assert read_round_decision(
            updated, members, expected_task=task, verify_history=True
        ) == "Invite 3 users."

        # The historical record still answers what the group decided earlier.
        receipt = support.episode_for_round(key)
        assert receipt is not None
        original = support.read_episode(receipt)
        assert original["has_replaced_source"]
        assert json.loads(original["text"])["synthesis"] == "Invite 12 users."
```

The function returns only the agreed, nonblank synthesis. All copies must
match the expected task and have `current` status. Missing, inconsistent or
withdrawn evidence returns `None`. Use `inspect_round` for diagnostics.
Invalid arguments, open transactions and database errors still raise.
Reading never invokes responders, searches for an alternative or changes
weights. The application must supply the round key. Random UUIDs have no
chronological order.

The reader compares SQLite change counters on each connection before and
after inspecting the copies. A detected write, even to an unrelated record,
can cause a conservative refusal. The check gives no lock across stores.
Serialize decisions with writes if the result must remain valid during use.

### Recheck a single fact before acting

By default, `current` describes the cited records. A second reading added
without replacing the first leaves that status unchanged. To require one
matching fact per participant **now**, pass a trusted, read-only
`unique_fact(kind, text)` predicate to either decision reader. You can
reuse `policy.accept` from a facts-only lookup. Supply it again after a
restart. The database never stores executable filters.

Each participant must have cited exactly one source in the selected
round. The reader checks active facts against the predicate, which must
return a boolean. The only matching ID must be the original source.
Another matching fact, even a duplicate, causes the reader to return
`None`. Notes and episodes cannot satisfy this check. It does not rank
alternatives, call a model or infer that different phrases mean the same
thing. A time cutoff selects the decision, while this extra check always
uses present evidence.

### Find the decision at an event time

Use `read_decision_at` when the question specifies a time instead of a
round. Supply a trusted, complete mapping from round UUIDs to event times
for one task and roster. Include pending rounds. The application maintains
this timeline outside the stores. Use a distinct task name for each
independent series that shares an agent.
Record an unknown time as `None`. All timestamps and the inclusive cutoff
must be timezone-aware. Comparisons use UTC.

The reader checks registered round receipts across all supplied stores.
An unlisted receipt for this task blocks the lookup, even if only one
agent saved it or it has since been retired. Without its timestamp the
reader cannot place it before or after the cutoff. An unlisted receipt
with an unreadable task also blocks the lookup. Receipts clearly belonging
to other tasks do not. This scan cannot detect an omitted event that left
no receipt in any supplied store. Run every council with a round UUID and
record the event before starting it. The reader trusts the supplied times.

The result is a pair of the selected round UUID and its agreed synthesis.
The reader selects the latest event at or before the cutoff, regardless of
insertion order. An unknown time anywhere, no eligible event, or a tie for
the latest eligible time returns `None`. A missing or withdrawn copy of
the selected round also returns `None`, with no fallback to earlier votes.
Every cited round must belong to the same task and roster, appear in the
timeline and precede its dependent round.

Evidence is checked **now**. A correction made today can invalidate a
decision from yesterday even if the cutoff is yesterday. To inspect the
original text of a withdrawn decision, use `read_episode()` with the local
receipt. For mixed-task dependencies, use the known-round reader with
history verification and check event ordering in the application.

### Check the history behind a decision

If the same agents worked together over several rounds, use
`read_round_decision(key, members, expected_task=task, verify_history=True)`
before reusing a result. The default checks the selected round and each
participant's local dependencies. The extra check follows every cited
episode to its round and checks **all participants** in that round too.
Each earlier round may have its own task, but its copies must agree on the
task and a nonblank decision. The reader visits each linked round once.

For example, after Support corrects 12 to 3, Servers might still recall
the original vote for 12. A new decision for 3 can have two locally current
copies. With history verification, the reader declines that new decision
because the first vote has an outdated Support copy. If neither agent
recalled the old vote, the same correction does not block the new decision.

Use this option with a known, stable roster and a round key for every cited
episode. An unkeyed episode, missing copy, conflicting record or dependency
cycle returns `None`. The check follows recorded references only. It cannot
tell whether a recalled source changed the answer. It does not retire records or change future searches.

### Follow a decision across changes in membership

If the roster changes, keep the participant list for each round in the
coordinator alongside its key. For example, East and West made the first
decision, West and North used it in the second, and North and South used
the second in the final round. Open each agent once for this read.

```python
from contextlib import ExitStack
from tempfile import TemporaryDirectory
from uuid import uuid4

from brainhouse import Agent, House, read_round_decision, run_council
from brainhouse.pilot import Reviewer, decide

with TemporaryDirectory() as root, ExitStack() as stack:
    house = House(root)
    east, west, north, south = [
        stack.enter_context(Agent(house.apartment(name), respond=Reviewer()))
        for name in ("east", "west", "north", "south")
    ]
    source = east.learn("Pilot capacity: 12")
    for agent in (west, north, south):
        agent.learn("Pilot capacity: 25")

    first, second, last = uuid4(), uuid4(), uuid4()
    history = {}
    task = "Pilot capacity"
    for key, members in [(first, [east, west]), (second, [west, north])]:
        run_council(task, members, round_id=key, arbitrate=decide,
                    require_current_sources=True, history_rosters=history)
        history[key] = members

    run_council(task, [north, south], round_id=last, arbitrate=decide,
                require_current_sources=True, history_rosters=history)

    def read():
        return read_round_decision(
            last, [north, south], expected_task=task,
            verify_history=True, history_rosters=history,
        )

    assert read() == "Invite 25 users."
    east.correct_fact(source, "Pilot capacity: 3")
    assert read() is None
```

During a live council, `require_current_sources=True` checks local
references. Adding `history_rosters` extends each check to the earlier
rounds behind those references. Even an empty mapping enables the guard.
A recalled episode without a round key, a missing roster, a partial save
or an outdated peer source raises `StaleProposal`. The standard agent
reports recall before calling its responder, so an incomplete past
decision can stop the proposal before it reaches a model. Earlier agents
may already have responded and recall may have reinforced the record.

The guard follows every reachable dependency again at each checkpoint.
Within a single live council, standard agents can reuse a round's direct
links while its roster, connections and SQLite versions stay unchanged.
A write in a distant participant's store triggers a fresh inspection of
the affected round even when newer copies stay unchanged. An open
transaction prevents verification. The temporary cache contains no
decision text and is discarded after the run. A later decision lookup
checks the records afresh. A failed graph check contributes no new cache
entries.

To reproduce the read comparison from the source tree, run

```sh
python -m pytest -q -s tests/test_revisions.py -k live_history_read_budget
```

This test counts calls to `read_episode` on two synthetic chains at
depths 1, 8, 32 and 64. It compares standard agents with a subclass
that uses the full check every time. Both must visit every distinct
episode and produce identical public events and decisions. The counts
measure historical reads only, excluding retrieval, writes and model
latency.

The guard does not retire any episode, substitute an older decision or
silently retry. If the application can
answer from facts alone, it can explicitly start a fresh round with
`RecallPolicy(kinds=("fact",))`. A job coordinator still needs to retain
the current key, roster and any partial receipts for recovery.

Supply only earlier rounds in `history_rosters`. With this mapping,
every cited round needs an entry, even if its roster matches the final
one. When reading a saved decision, a missing entry returns `None`.
Unreferenced entries are ignored.
Each participant who cited a round must appear in that round's roster.
Reuse the same open Agent instance wherever its name occurs. Conflicting
instances return `None`. As for the final round, a roster must contain
at least two distinct participant names.

The check reads the participating stores without invoking a model or
changing weights. It checks for writes during inspection, including in
stores used only by earlier rounds. A correction by East can invalidate
the final result even though East left after the first round. The caller
still has to supply complete, trustworthy rosters. Minimal custom records without
either `my_final` or `critiques_received` have no reviewer evidence.
Their original membership cannot be inferred. Even for standard episodes,
the labels do not authenticate the author or protect against coordinated
changes to all copies. Event-time lookup with `read_decision_at` still uses a fixed roster.

## Observe a live session

Pass `observe=events.append` to `run_council` to collect event dictionaries.
For live rendering, pass a synchronous function that handles each event as it
arrives. Sequence numbers start at one. Two standard agents emit eleven events.

| Stage | Payload beyond `seq` and `stage` |
| --- | --- |
| `task` | Task text |
| `recall` | Agent name and hits with apartment-local IDs and scores |
| `propose` | Agent name and public proposal |
| `critique` | Reviewer, target and public review |
| `revise` | Agent name and public revision |
| `synthesize` | Public decision |
| `saved` | Mapping from each agent name to its local episode ID |

Only publish task text and callback replies that are suitable for the audience.
The observer omits raw prompts and retrieved bodies. A callback can still repeat
its inputs. If the observer raises, execution stops at that boundary. Already
committed reinforcement and episodes remain. Reaching `synthesize` does not
guarantee that all episode writes succeeded. Wait for `saved` to confirm that.

The [studio](studio.md) adds snapshots from a new synthetic house. Its export
format is specific to the pilot and never reads an existing user's apartments.
