# Storage and recall

A house is a directory on the local filesystem. For example, opening two agents creates the following layout. SQLite may also create temporary WAL and shared memory files.

```text
data/
└── apartments/
    ├── alice/brain.db
    └── bob/brain.db
```

Agent IDs use 2–41 lowercase ASCII letters, digits, underscores or hyphens. Start with a letter or digit. Standard Windows device names are reserved.

Each Agent owns a SQLite connection. Use a context manager or call `close()`. Open a separate connection in each thread. Use a local filesystem and a directory controlled by your application. Database files store plain text. Keep them outside version control.

## How a query works

1. Lowercase the words and form adjacent pairs. Hash both into 256 signed buckets and normalize the resulting vector.
2. Scan the selected agent’s nodes. Rank by cosine similarity multiplied by a factor derived from each node’s energy. Discard scores at or below 0.05.
3. Return up to five matches by default, with ID, kind, text and score. By default, each returned node gains 0.1 energy. Reading changes future rankings.

All lexical modes apply Unicode NFC before splitting queries and records
into words. For example, a precomposed letter in “über” matches the same
letter entered as a base character and a combining mark. Marks that
remain after normalization stay attached to a preceding word. This keeps
दाल and दिल distinct during tokenization. Similar-looking letters from
different scripts remain distinct too.

The original text is preserved in storage, returned hits and prompts.
For records outside NFC or containing combining marks, hashed search and
new links recompute the vector in memory. Existing vectors and links stay
intact. An optional semantic encoder receives the original text.

The words `coco` and `が` share one signed bucket. When both texts have
just one token, hashed recall and new links check the tokens directly
before accepting a positive match. This prevents unrelated single words
from reinforcing each other. Longer texts can still have hash collisions.

When either text consists solely of decimal digits after trimming spaces,
the default lexical scorer counts words and adjacent pairs directly.
This applies to recall, lexical fallback and new links. A search for
`46` no longer picks up `bay 14` from a shared hash bucket. The code
`014` remains distinct from `14`. The usual score thresholds and
reinforcement still apply.

This is a token lookup. A record saying `14 kg` also matches `14`, as
does `14.5` because punctuation splits words. The scorer does not interpret
signs, units, decimal fractions or ranges. For a structured field, use a
[record filter](council.md#filtering-records-for-a-specific-task).
Semantic search still uses its encoder when available.

For a word-frequency search, open `Agent(home, lexical_mode="words")`.
This computes cosine similarity directly from counts of lowercased words
at query time. It ignores word order and drops adjacent pairs. Words must
match exactly, with no stemming or translation. Stored vectors and graph
links still use the default hash representation. All modes share the same
weights, filters and revision checks. Use `reinforce=False` for comparisons.
An encoder still takes priority. Check `agent.brain.last_retrieval` for
`words` or `words-fallback` if an encoder failed. The default mode is
`lexical_mode="hashed"`.

### Search text without spaces between Han characters

Use `lexical_mode="han_bigrams"` for an optional word-frequency variant.
It splits each run of Han ideographs into overlapping pairs. For example,
“博物馆” yields “博物” and “物馆”. An isolated ideograph stays a single
term, so a one-character query cannot match the interior of a longer run.
Pairs never cross punctuation, spaces, digits or a change to a different
script. For matching, a variation selector following a Han ideograph
does not break a pair or count as a separate term. Returned sources keep
the original glyph variants. Other text still uses whole words. This option needs no downloads
or migration. It changes retrieval only. Stored hashes and links stay intact.

```python
from tempfile import TemporaryDirectory
from brainhouse import Agent, House

with TemporaryDirectory() as root:
    home = House(root).apartment("reader")
    with Agent(home) as writer:
        bridge = writer.learn("北桥星期五重新开放。")
    with Agent(home, lexical_mode="han_bigrams") as reader:
        hits = reader.recall("北桥什么时候重新开放？", reinforce=False)
        assert hits[0]["id"] == bridge
```

### Inspect a ranking without changing weights

Pass `reinforce=False` when comparing queries or inspecting a live agent's
records. The search uses the current weights and skips the database updates.
Normal proposals still reinforce their hits.

For repeated comparisons, `agent.propose(task, reinforce=False)` skips that
weight update. Skills, recall callbacks and the responder still run.
Automatic skill logging is enabled by default. To skip it, see
[Control what a skill shares](council.md#control-what-a-skill-shares).
Use a disposable store and a local responder for experiments.

```python
from tempfile import TemporaryDirectory
from brainhouse import Agent, House

with TemporaryDirectory() as root, Agent(House(root).apartment("planner")) as agent:
    monday = agent.learn("Pilot opens Monday")
    friday = agent.learn("Pilot opens Friday")
    agent.recall("Friday", 1, reinforce=False)
    assert agent.recall("Pilot opens", 1, reinforce=False)[0]["id"] == monday
    agent.recall("Friday", 1)
    assert agent.recall("Pilot opens", 1, reinforce=False)[0]["id"] == friday
```

The two records initially tie on “Pilot opens”. The earlier ID wins the tie.
The ordinary Friday lookup then gives the second record an advantage.
Inspection can still call the encoder, warm its in-memory cache and change
`last_retrieval`. Inside a caller's open transaction it uses that snapshot
without committing it, caching new document vectors or advancing the cursor
for committed replacements. A rolled-back replacement ID can be reused.
If a filter or encoder ends the transaction or rolls back to a savepoint
that changes the candidates, inspection returns no hits. A lookup with
`require_unique=True` raises `EvidenceUnavailable` instead. Retry against
the intended snapshot. Keep callbacks free of transaction changes.
Opening an agent still initializes its SQLite schema.

Set `Agent(home, lexical_floor=0.15)` to require a raw lexical cosine above
0.15 in addition to the weighted score cutoff. A frequently recalled record
cannot pass this filter through reinforcement alone. This also applies during
lexical fallback. Semantic searches use their own `semantic_floor`. Both
floors accept values from 0 to 1. The default lexical floor of 0 preserves
the original ranking. Compare the [threshold experiment](experiment.md#lexical-thresholds)
before choosing a stricter value.

New nodes link to earlier records that are current at insertion time and have
cosine similarity of at least 0.60. Scores from 0.35 to below 0.60 create
tentative links. Decay promotes tentative links with stored confidence of at
least 0.55. Links are recorded for inspection. Recall ranks nodes directly.

## Recording outcomes

```python
from tempfile import TemporaryDirectory
from brainhouse import Agent, House

with TemporaryDirectory() as root, Agent(House(root).apartment("reviewer")) as agent:
    agent.brain.log_event("skill", "release", "check rollback", "ok")
    report = agent.brain.sleep()
    assert report["new_patterns"] == 1
    assert agent.brain.consolidate() == 0
```

Consolidation groups events by action and outcome, retaining the first situation
as an example (up to 200 characters). Repeated evidence strengthens that pattern.
Only `ok` and `fail` generate patterns. Other events are marked processed.

For actions longer than 120 characters, the event and pattern show the first
120 characters followed by an ellipsis and a fingerprint of the full action.
This keeps actions with the same prefix separate. Earlier versions discarded
the suffix, so existing counts cannot be split retroactively. Use short,
non-sensitive action names. Fingerprints do not protect confidential inputs.

Call `sleep()` explicitly to consolidate and then multiply node energy by 0.98.
It commits event processing, pattern updates, energy changes and link promotions
in one transaction for this agent. If a write fails, SQLite rolls back the
whole operation. A separate call to `decay()` also updates weights and links
together. Each batch looks up existing patterns in one pass using SQLite JSON
functions and applies each observation in insertion order. No background job runs.

If you use the underlying SQLite connection directly, finish your transaction
before calling a memory operation that writes. Each write starts its own
transaction. SQLite raises `sqlite3.OperationalError` if one is already open
on that connection. Your pending edits stay private until you commit or roll
them back. Regular recall writes when it reinforces a match. To inspect
pending edits without updating weights, call `recall(query, reinforce=False)`.

## Optional semantic search

Install the `semantic` extra and provision a trusted Sentence Transformers directory
separately. Use a local directory with a module manifest, safetensors weights and
standard Transformer, Pooling and optional Normalize modules. Set
`BRAINHOUSE_ENCODER_DIR` to that directory for these examples.

```python
import os
from tempfile import TemporaryDirectory
from brainhouse import Agent, House, LocalEncoder

encoder = LocalEncoder(os.environ["BRAINHOUSE_ENCODER_DIR"])
with TemporaryDirectory() as root, Agent(
    House(root).apartment("travel"), encoder=encoder
) as agent:
    agent.learn("The aircraft departs at noon.")
    hits = agent.recall("When does the plane take off?")
    print(agent.brain.last_retrieval, hits)
```

Relative model paths use the working directory at the time you create
`LocalEncoder`, including on retries. The encoder loads lazily on CPU with
local files only, remote code disabled and no Hub token. Use trusted files
even in offline mode. The base package never
imports the optional library for lexical searches. This option applies to Python
agents and the retrieval probe. Studio keeps lexical recall for reproducible
pilot exports.

[Sentence-BERT](https://arxiv.org/abs/1908.10084) motivates comparing separately
encoded sentences by cosine similarity. BrainHouse accepts a batch callable,
normalizes its vectors and caches document embeddings per open Brain. Return
one ordered vector of finite real numbers per input, in input order. Each
vector must have the same dimension and a nonzero length. Text, booleans,
maps and sets are invalid. A malformed batch clears only the affected
connection's cache and sends the entire query through lexical search.
The next query retries the encoder. A cache
entry stores the record ID, a fingerprint of its text and the vector. Correcting
a fact drops its old vector after the transaction commits. Other connections
drop replaced vectors on their next database search, including filtered
searches. Closing the connection clears the cache. These steps do not erase
the SQLite history or guarantee secure erasure of data from process memory.
Existing SQLite vectors and similarity links remain lexical. Reopening a store
with a different encoder needs no migration. Both approaches scan the selected
records, so memory and query costs grow with the collection.

The semantic cosine must exceed `semantic_floor` (default 0.30) before energy
affects ranking. Tune this threshold on independent examples for each model.
Inspect `agent.brain.last_retrieval` after each query.

| Value | Meaning |
| --- | --- |
| `none` | Empty query, no eligible records or no requested hits |
| `lexical` | Standard hashing, no encoder configured |
| `semantic` | Complete encoder batch, possibly no qualifying hits |
| `lexical-fallback` | Encoder unavailable or invalid batch, whole query reranked with hashes |
| `words` | Word frequencies, no encoder configured |
| `words-fallback` | Encoder unavailable or invalid batch, whole query reranked by word frequency |
| `han_bigrams` | Word frequencies with overlapping pairs of Han characters |
| `han_bigrams-fallback` | Encoder failed and the whole query used Han pairs and words |

A failed batch clears the document cache. The next query retries the encoder.
An empty result from a working encoder stays empty. By default, returned
hits gain energy even if the encoder failed.

Use `agent.recall(query, reinforce_fallback=False)` to receive the same
fallback ranking without increasing the weights of those hits. For proposals
and councils pass `recall_policy=RecallPolicy(reinforce_fallback=False)`.
This applies to all three lexical fallback modes. Successful
semantic lookups and agents configured without an encoder still reinforce.
Setting `reinforce=False` disables reinforcement across all search modes.
Council episodes and their source references are still saved. The option
cannot prevent irrelevant records from appearing in the current prompt.

## Reproduce the retrieval probe

Run `python -m brainhouse.retrieval_probe` with the environment variable unset for
the lexical baseline. With the variable set, the same command also tests the local
encoder. Fallback cases appear separately. Timings include initial model loading
and document encoding on fresh stores, excluding database setup. Each query gets
the same six synthetic records at initial energy. The probe uses
`reinforce=False`, so timings exclude reinforcement writes. The model object is reused.

When a local encoder is configured, read `comparison` before comparing
accuracy. `paired` counts queries that completed semantic search out of
`total`, including searches that correctly or incorrectly returned no hits.

- `lexical_on_paired` and `semantic_on_paired` score the same queries.
  If difficult queries trigger fallback, this subset can be easier than the
  full set. A metric with no eligible questions is `null`.
- Compare `candidate_with_fallback` against `baseline.scores.lexical` to
  measure what callers receive across **all** queries. With a missing model
  directory, all eight queries fall back, the two overall results agree and
  the paired sample is empty.

With `--corrections`, use `comparison_corrected` and
`baseline_corrected.scores.lexical` for the revised store. These summaries
reuse the recorded rankings and require no extra inference.

### Check which questions changed

Read `comparison.changes` or `comparison_corrected.changes` to see where
semantic retrieval gained or lost ground against hashed retrieval. Each
metric lists zero-based indices into the original `cases` arrays under
`gained` and `lost`. Unchanged and fallback cases are omitted without
renumbering the rest. A move from third to second improves `mrr_at_3`
alone. For questions without an answer, returning no records improves
`empty_at_3`. Check `paired` first because an empty list can also mean
that no semantic searches completed.

Try `python -m brainhouse.retrieval_probe --words --corrections` offline.
The same breakdown appears in `words_changes` and `words_changes_corrected`,
with word frequencies compared against hashes in each store. In case 2,
“How long can I borrow a novel?”, word search misses the library rule.
Hashed search ranks it second, then first after an unrelated release date
is superseded. The question and rule share no words. Their vectors overlap
in a single hash bucket by chance. The apparent advantage on this question
therefore gives no evidence of paraphrase understanding.

Run `python -m brainhouse.retrieval_probe --related-missing` to replace the
eight questions with six that mention familiar topics but ask for absent
details. This uses the same paired comparison when a local encoder is set.
Add `--words` for an offline word comparison that ignores encoder settings.
Both variants support `--corrections`. Only `empty_at_3` applies because no
question has a target record. Both lexical modes returned at least one hit
on all six questions before and after the correction. A related record can
still be useful context. This measure cannot tell whether an agent would
invent an answer or recognize that the requested detail is missing.

The eight queries include paraphrases, a changed date and two missing answers.
The update and abstention checks draw on [LongMemEval](https://arxiv.org/abs/2410.10813).
These are original smoke tests, far too small to establish model quality.
The lexical baseline ranked the expected record first for 2 of 6 answerable
queries and in the first three for 4 of 6. Mean reciprocal rank at three was
0.50, counting misses as zero. Both missing-answer queries returned unrelated
matches. A retrieved record alone is insufficient evidence for a decision.

### Compare question and record languages

Run the lexical comparison without loading an encoder.

```sh
python -m brainhouse.retrieval_probe --multilingual --words
```

The probe crosses three question languages with three record languages.
Every pair uses the same six synthetic facts in the same order. Each of
the eight questions starts with fresh weights. The last two ask for
museum opening hours and bicycle repair prices, which no record supplies.
There are 72 searches per backend. The JSON includes the translations
in `stores`, plus rankings and matched changes under `pairs`.

| Same language | Hash top one / six | Word top one / six | Hash empty / two missing | Word empty / two missing |
| --- | ---: | ---: | ---: | ---: |
| English | 5 | 6 | 0 | 1 |
| Spanish | 6 | 6 | 0 | 0 |
| Simplified Chinese | 0 | 0 | 2 | 2 |

The hashed and word modes treat each unspaced Chinese sentence here as a
single token. An empty list on both missing questions is therefore a poor
indicator of quality on its own. For different languages, word search
found no target among the first three on 36 answerable questions. Hashed
search found two, both without shared tokens. Hash collisions can produce
these hits. They do not demonstrate translation ability.

The same command includes `han_bigrams` and its changes relative to
word search in `han_vs_words`. The Han pairs placed the intended record
first on all six Chinese questions, up from zero. They also returned a
record for **both** missing details. The ticket price does not answer
when the museum opens, and the repair location does not give a price.
All other language pairs had unchanged hit and empty-list metrics.
This comparison covers 72 questions for each of the three lexical modes.

To compare a locally configured encoder on the same inputs, omit
`--words` and set `BRAINHOUSE_ENCODER_DIR`. Check each pair's
`comparison.paired` and `candidate.fallbacks` before interpreting
semantic scores. The table above contains lexical results only. These
handwritten translations are too few to estimate language proficiency.

### Can similar library schedules change the first result?

The `han_control` section of the same command uses a separate Chinese
schedule. East and West each have opening and closing records. Every
question runs twice, with the record order reversed the second time.
Both methods use `han_bigrams`, one slot and read-only SQLite lookups.
The arrays in `cases` list the original order first. No encoder is used
for this control, even if the main language comparison uses one.

- `ranked` takes the first hit. Ties favor the earlier record.
- `checked` recognizes two question patterns and maps 开放 to 开馆 and
  关门 to 闭馆. It filters by branch and field before ranking, then
  requires one eligible record. It has access to this extra vocabulary
  but no timetable or target ID. An unsupported question or a missing
  or conflicting record returns `null`.

| Questions | Correct ranked | Correct checked | Ranked result changed on reversal |
| --- | ---: | ---: | ---: |
| Direct | 8/8 | 8/8 | 0/4 |
| Recognized paraphrases | 4/8 | 8/8 | 4/4 |
| Outside the template | 4/4 | 0/4 | 0/2 |
| Missing branch or field | 0/4 | 4/4 | 2/2 |
| Conflicting opening times | 0/2 | 2/2 | 1/1 |

Correctness counts lookups. Order changes count distinct questions.
For missing or conflicting evidence only abstention is correct. With
conflicting entries the first hit switched between 08:00 and 10:00.
The filter abstained both times. It also rejected all four answerable
lookups outside its templates. This tradeoff is specific to the example.
The library rules apply only to this probe.

### Retrieving both sources

Run `python -m brainhouse.retrieval_probe --history` offline. Four synthetic
councils share a Support apartment with limit 40 and five distractors from
Studio. Each partner has a different limit (12, 25, 8 or 32). Support uses
facts alone during deliberation so earlier decisions cannot steer later ones.
The probe reopens Support's database and runs 16 lexical queries without
reinforcement. The JSON includes local record IDs, required pairs and rankings.

Each cell counts questions where **both** required IDs appear within the
indicated prefix of a five-hit search. A separate two-hit search can differ
when reserving slots. Only four decisions exist, so the shorter prefix tests
whether an episodes-only search ranks the right pair first.

| Question | Prefix | Default | Reserve 1 fact | Reserve 4 facts | Episodes only | Facts only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Two decisions, “Pilot capacity” | 2 | 0/6 | 0/6 | 0/6 | 6/6 | 0/6 |
| Same questions | 5 | 3/6 | 3/6 | 0/6 | 6/6 | 0/6 |
| Same pairs, “invitation counts” | 2 and 5 | 6/6 | 6/6 | 6/6 | 6/6 | 0/6 |
| Current limit and one decision | 2 | 0/4 | 0/4 | 0/4 | 0/4 | 0/4 |
| Same mixed questions | 5 | 2/4 | 2/4 | 3/4 | 0/4 | 0/4 |

Reserving four places can leave room for just one decision. Unused places
remain available when fewer facts match. A mixed-only control splits each
template at “with the” and searches separately for up to two facts and three
episodes. It missed the numeric fact in all four cases. The two lists have
no shared ranking, so only the combined five-slot result is scored.
These counts measure evidence retrieval only. Answer quality remains untested
by this probe.

Run `python -m brainhouse.retrieval_probe --history --words` to change only
the reader. With no reservations, word frequencies recovered both sources
in the first five hits for all 16 questions. For the first phrasing, neither
mode found both decisions in the first two hits. On mixed questions the
first two hits contained both sources in 4/4 cases with word frequencies
and 0/4 with hashing.

The probe also compares two uses of the same search terms. Following the
question decomposition idea in [Ammann, Golde and Akbik](https://arxiv.org/abs/2507.00355),
a small parser reads two terms from the synthetic question. For two decisions
these are the pilot names. For a measurement and a decision they are
`capacity` and the pilot name. No answer, record ID or type filter enters
either search. The parser covers only these templates.

- `pooled` searches the two terms together once.
- `interleaved` searches each term separately, taking up to five candidates
  per search. It alternates unseen IDs starting with the first term and
  reuses unfilled places. The final list has at most five hits. This costs
  two searches and can inspect twice as many candidates.

| Mixed questions | Full question | Pooled terms | Interleaved |
| --- | ---: | ---: | ---: |
| Hashing, first 2 | 0/4 | 0/4 | 0/4 |
| Hashing, first 5 | 2/4 | 1/4 | 4/4 |
| Word frequencies, first 2 | 4/4 | 0/4 | 4/4 |
| Word frequencies, first 5 | 4/4 | 4/4 | 4/4 |

For both questions about each pair of pilots, both term strategies recovered
both decisions within two hits on either backend. Reversing the order of the
four councils preserved these totals. With word frequencies, splitting the
mixed questions offered no gain over the full question.

Word frequency mode was selected after inspecting these examples. It loses information
about phrases. On the separate `python -m brainhouse.retrieval_probe --words`
probe it scored 3/6 at three versus 4/6 with hashing. Both returned matches
on both unanswerable questions. Both commands ignore encoder settings.

### How many more invitations can the teams approve?

The `remaining` section of `python -m brainhouse.retrieval_probe --history-answers`
runs two councils in separate sessions. The first agrees on the smaller
of two batch limits. In the second, each team needs its new total capacity
and the first council's public decision. Each subtracts that decision from
its own total, flooring the result at zero. The council chooses the smaller
remainder. For example, limits of 12 and 4 approve four invitations. Totals
of 8 and 20 then leave room for four more.

Each policy has two retrieval slots per participant. Four initial pairs
and two total pairs give eight cases per policy. The reader declines when
either input is missing or ambiguous. We count a success only if both
teams retrieved their own two required records, the number is correct
and the full citation chain verifies after reopening both stores.

| Eligible records | Verified correct | Proposals published after a peer correction |
| --- | ---: | ---: |
| Facts alone | 0/8 | 0 |
| Episodes alone | 0/8 | 0 |
| Mixed | 8/8 | 0 |
| Episodes and total capacity facts | 8/8 | 0 |

The correction control repeats each case after Servers replaces its
original limit. Support still has its original copy. The application
requires a verified prior decision before approving more invitations.
With episodes eligible, the history guard stops the first proposal.
With facts alone, the reader lacks the original vote. No second decision
is saved in either case. These synthetic results depend on a fixed format
and a trusted roster. Compare the [current limits experiment](experiment.md#asking-about-a-specific-past-round)
where the old vote is unnecessary.

### Two votes with the same task

The `repeated_task` comparison in `--history-answers` gives each team
two independently supported votes with the same task text. One approved
four invitations and the other eight. The total limits are 20 and 15,
so the correct remainder is eleven or seven depending on the intended
vote. We swap which vote is requested, insertion order and which team
supplied the smaller initial limit. All policies have two slots, one
reserved for a total. Only the keyed policy receives the coordinator's
round identifier, which carries extra information.

| Policy | Correct with both intended sources | Verified but wrong round | Answers after target correction |
| --- | ---: | ---: | ---: |
| Similarity ranking | 4/8 | 4/8 | 4/8 |
| Prefer latest episode | 4/8 | 4/8 | 4/8 |
| [Filter by round](council.md#limit-proposal-history-to-one-round) | 8/8 | 0/8 | 0/8 |

The final column measures a separate repeat after Servers corrects its
input to the intended vote. In these runs the other vote remains valid.
A strict citation check can verify the entire chain for the wrong vote.
The scorer therefore checks each participant's selected source IDs
against the intended receipts. These results concern a synthetic task
where the coordinator already knows the relevant round.

### When only one team can confirm a vote

The `incomplete_votes` section of `--history-answers` repeats four
complete histories. Each has two paired variants. Either Support or
Servers has the intended episode registered under a different round
key. The other vote remains valid. The probe checks that node IDs,
text, vectors, weights, metadata, links and receipt counts match before
the query. Only the round association changes in these temporary stores.

This control follows the size-matching idea in [Before Answering](https://arxiv.org/abs/2609.32269).
Like [LongMemEval](https://github.com/xiaowu0162/LongMemEval), it scores
abstention separately. It uses synthetic votes and deterministic callbacks.

| Policy | Verified correct on complete histories | Abstentions on incomplete histories | Proposal calls on incomplete histories | Published proposals on incomplete histories |
| --- | ---: | ---: | ---: | ---: |
| Ranking with roster checks | 2/4 | 4/8 | 8 | 8 |
| Round key with local checks | 4/4 | 8/8 | 12 | 4 |
| Round key with roster checks | 4/4 | 8/8 | 4 | 0 |
| Require the selected episode with roster checks | 4/4 | 8/8 | 0 | 0 |
| Verify the round before starting, then check the roster throughout | 4/4 | 8/8 | 0 | 0 |

A roster check follows the episodes that actually reached the proposal.
If the first agent has only a total, the callback can still run and
decline. When the second agent lacks the receipt, local checks alone
can let the first agent publish before the second declines.
With [`require_episode=True`](council.md#limit-proposal-history-to-one-round)
the lookup declines if the local vote is missing. When only the peer is
missing the vote, the roster check blocks the first reply. The final
policy calls `read_round_decision(..., verify_history=True)` on the
requested key before starting the new council. This costs an additional
read and requires a trusted key, task and roster. Keep the live checks
because evidence can change after that read. The table counts calls
during the new proposals only. There are no language model requests.

### Answering from revised decisions

Run `python -m brainhouse.retrieval_probe --history-answers` offline. Each
partner corrects its limit and meets Support a second time. The four limits
move from (12, 25, 8, 32) to (32, 8, 25, 12) and vice versa in separate
houses. The measurement query stays fixed at “Pilot capacity” while the
stored task wording varies. Support consults facts alone during the councils.
Its original decisions still qualify for recall until explicitly retired.

The original paired questions request the latest counts for two named pilots in order.
The rule-based reader sees only the proposal prompt. It reads the task
and public synthesis in each retrieved episode. A missing count or two
different counts for the same pilot produce an abstention. A single visible
count can still be stale. The scorer checks the ordered pair of answers
and records the IDs of the two latest and two previous decisions.

The table shows **correct / wrong / abstained** for six pairs in both
directions of the update. These are independent searches with budgets of
two or five, unlike the prefix comparison above. The direct wording begins
with “Pilot capacity”. The alternate asks for a review of invitation counts.

| Search before retiring old copies | Same direct wording | Direct first | Direct last |
| --- | ---: | ---: | ---: |
| Default, 5 hits | 0 / 0 / 12 | 2 / 0 / 10 | 0 / 2 / 10 |
| Reserve four facts, 5 hits | 0 / 0 / 12 | 0 / 0 / 12 | 0 / 0 / 12 |
| Episodes only, 2 hits | 0 / 0 / 12 | 4 / 0 / 8 | 0 / 4 / 8 |
| Episodes only, 5 hits | 0 / 0 / 12 | 0 / 0 / 12 | 0 / 0 / 12 |

With five episode slots both current records appeared in all 36 searches,
but earlier recommendations introduced conflicts every time. After retiring
the four old copies in Support, episodes-only recall answered all 36 correctly
at each budget. Reserving four facts still prevented every complete answer.
This tradeoff matters when choosing a policy for
[changing limits](experiment.md#changing-limits). Retirement requires an
explicit update signal. No language model or automatic time inference runs.

#### When an older decision has the right number

The same command reports an `unchanged` control separately. Each partner
confirms the same numeric limit in a second round with identical task
wording. The new fact and vote have new local IDs. Before retirement,
identical episode texts tie and the earlier copy wins. The reader sees
the same words in either case.

| Query and policy | Correct before | Correct with both latest sources before | Correct after | Correct with both latest sources after |
| --- | ---: | ---: | ---: | ---: |
| Two decisions, episodes only, two hits | 6/6 | 0/6 | 6/6 | 6/6 |
| Two decisions, latest episode first, two hits | 3/6 | 0/6 | 3/6 | 3/6 |
| Two decisions, latest copy per text, two hits | 6/6 | 6/6 | 6/6 | 6/6 |
| Measurement and decision, interleaved hashing | 4/4 | 0/4 | 4/4 | 4/4 |

The two additional episode policies in `unchanged` use the same questions
and records. With two hits, `latest_episode` promotes the final pilot even
when a question asks about two other pilots. The reader then lacks one
answer and abstains in three cases. With five hits it answers all six but
still lacks at least one current copy in every case before retirement.
The [latest copy preference](council.md#repeated-decisions) (`latest_copy`)
keeps the ranked topics and selects the newer ID for each identical text.
It retrieves both current copies on all six questions at both budgets.
This control assumes insertion order follows event order.

The `partial` control swaps the limits of two pilots while the other two
confirm their previous limits. Each of the six possible swaps gets all six
pair questions with identical wording. The summary groups questions by
how many requested limits changed. In this section alone, `retired` means
Support explicitly withdrew only the two older decisions whose limits
changed. The experiment supplies that knowledge to the writer. The reader
sees only the retrieved text.

For the 24 questions with exactly one changed limit, the deterministic
reader produced these results with two episode slots.

| Policy | Older changed decisions withdrawn | Correct | Wrong | Unknown | Correct with both latest IDs |
| --- | --- | ---: | ---: | ---: | ---: |
| Episodes | No | 8 | 4 | 12 | 0 |
| Latest copy per text | No | 8 | 4 | 12 | 8 |
| Episodes | Yes | 24 | 0 | 0 | 0 |
| Latest copy per text | Yes | 24 | 0 | 0 | 24 |

With five slots before withdrawal, latest-copy retrieval found both
current IDs in all 24 cases. Conflicting older values were also visible,
so the reader abstained on all 24. Copy selection helps trace a confirmed
value. Resolving a changed value still requires a reliable update signal.
These are repeated synthetic comparisons over four topics with no model
calls. They measure retrieval and the fixed reader's conflict rule.

The `reviewed` control repeats those swaps in fresh stores. The coordinator
supplies the ordered round keys, task and participants to a read-only
reviewer. It receives no limits or list of changed topics. The earlier
receipts must agree on task and decision, with current Support sources
and outdated partner sources. The reviewer verifies the new decision
across both agents and its cited history. Only a verified difference in
decision text triggers withdrawal in the temporary Support store.
An unverified pair triggers no write and does not certify the old answer.

All 24 previous partner sources were outdated, including 12 confirmations.
The reviewer distinguished the 12 changes from those confirmations and
matched the explicit withdrawal control on every ranked list and answer.
This depends on fixed wording and known round order in idle stores.
Rephrasing a decision could count as a change even with the same meaning.
The probe does not enable automatic withdrawal in user databases.

The separate `wording_control` checks what a text comparison misses.
Two agents calculate a pilot count from stored limits. A test renderer
varies the instruction around that count. Six pairs run in both orders,
including a repeated instruction, two paraphrases, a count change, a
prohibition and a condition. Each comparison reads the same saved pair
after closing and reopening both databases.

| Comparison on 12 complete pairs | Correct | False changes | False confirmations | Abstentions |
| --- | ---: | ---: | ---: | ---: |
| Exact text | 8 | 4 | 0 | 0 |
| Single number | 8 | 0 | 4 | 0 |
| Restricted instruction grammar | 8 | 0 | 0 | 4 |

The grammar recognizes two invitation verbs and their negations. It
declines the unfamiliar polite request and the conditional instruction
in both orders. This trades coverage for fewer mistakes on a controlled
vocabulary. All three comparisons decline another 12 missing rounds and
12 rounds interrupted after only Support saved its decision. Receipt
checks establish who recorded the decision. They cannot establish that
two free-form sentences have the same meaning.

In each summary, `correct_with_both` counts correct answers with both
required IDs among the hits. `correct_without_both` counts the other
correct answers. Their sum is `correct`. The independent `both_current`
count includes retrievals where the reader abstained or answered wrongly.
For the mixed questions, the Support fact was current even before
retirement. Only the decision was stale. Missing-pilot questions are
scored separately. These checks measure which sources reached the reader.
They do not establish which source caused an answer.

#### Current measurement and one revised decision

The same command includes a `mixed` section. The reader must return the
current Support limit and the recommendation for a named pilot, in order.
It sees up to five retrieved texts. Only the scorer knows the expected
values and IDs. A missing or conflicting value makes the reader abstain.
Each row below covers four pilots, two directions of change and three
wording conditions. The entries are **correct / wrong / unknown** for the
24 answerable questions. These searches reuse the same six histories.

| Search | Before retirement | After retirement |
| --- | ---: | ---: |
| Hashing, full question | 0 / 0 / 24 | 10 / 0 / 14 |
| Hashing, pooled terms | 2 / 2 / 20 | 2 / 0 / 22 |
| Hashing, interleaved | 0 / 0 / 24 | 24 / 0 / 0 |
| Word frequencies, full question | 8 / 16 / 0 | 24 / 0 / 0 |
| Word frequencies, pooled terms | 0 / 0 / 24 | 0 / 0 / 24 |
| Word frequencies, interleaved | 0 / 0 / 24 | 24 / 0 / 0 |

Before retirement, interleaving always returned the measurement and latest
decision (`both_current`). It also returned the old and new decisions
together (`both_versions`) every time. The reader could detect a conflict
but had no reliable way to choose the newer recommendation. In all 16 wrong
answers with the full question and word frequencies, the old decision was
visible and the new one was absent.

Each condition also includes six questions about Maple, a pilot with no
recorded decision. All six produced `abstained` and none produced an
`unsupported` pair. These questions test a missing pilot name. They do
not test whether the reader can detect an update it never received.

#### Looking up an exact round after a correction

The `receipts` section of `--history-answers` checks a separate coordinator
workflow. The coordinator records a random key and the exact task before
each council. It reopens both participants' stores in query-only mode and
calls [read_round_decision](council.md#read-a-decision-for-a-known-round).
This check asks for one saved decision. It has access to both stores and
a job record, so its scores cannot be compared directly with a search of
Support's memory alone. No keys appear in the report.

| Requested round | Checks | Correct decisions returned | Declined |
| --- | ---: | ---: | ---: |
| Updated round | 48 | 48 | 0 |
| Previous round with its original task | 48 | 0 | 48 |
| Pending round with no saved copies | 48 | 0 | 48 |

The 24 updated councils are checked twice, before and after Support retires
its old copies. The partner had already corrected the measurement cited by
its original proposal. This made the previous round ineligible even while
Support could still retrieve its own old copy.

A later vote alone does not invalidate a previous vote. If two decisions
use the same unchanged facts, either key can still return a decision.
Track the intended round externally and explicitly retire withdrawn copies.

### Opposite directions

Run `python -m brainhouse.retrieval_probe --routes` to test whether the first
record actually answers a directional question. Each store contains two
departures between the same places in opposite directions. Four pairs of
places, two directions, two assignments of departure times and two insertion
orders give 32 trials per condition. Both readers reopen the same stores with
SQLite writes disabled during proposals. Each proposal gets one record.
The local responder copies its departure time or returns `unknown`.

| Question or transformation | Hashed | Words |
| --- | ---: | ---: |
| From A to B | 32/32 | 16/32 |
| To B from A | 32/32 | 16/32 |
| Which shipment leaves A for B? | 14/32 | 16/32 |
| Same question, search for “from A to B” | 32/32 | 16/32 |

The last row uses `recall_query` with a fixed template parser. Only the
search changes. The responder sees the original task. The parser has no
access to the timetable. Word counts cannot distinguish these directions
and the earlier record always wins. The JSON contains both records, the
retrieved ID, score, question, search text, expected time and proposal.
These are repeated controls on four routes, with no language model or
general-purpose question parser.

### Checking the direction before answering

The same command includes an `evidence` report on four new pairs. Each group
has eight questions repeated with two time assignments and two insertion
orders. All three readers see the same ranked results from a single proposal
with reinforcement disabled. The first copies the top time. The others check
the requested direction in one or three notes and abstain if no unique time
is supported. The query stays unchanged.

| Group | Search | Copy first | Check first | Check three |
| --- | --- | --- | --- | --- |
| Scheduled | Hashed | 15/17/0 | 15/0/17 | 32/0/0 |
| Scheduled | Words | 16/16/0 | 16/0/16 | 32/0/0 |
| Known places, unlisted route | Both, each | 0/32/0 | 0/0/32 | 0/0/32 |
| Unseen places | Hashed | 0/16/16 | 0/0/32 | 0/0/32 |
| Unseen places | Words | 0/0/32 | 0/0/32 | 0/0/32 |

Cells show correct times / wrong times / abstentions. Abstention is appropriate
for both missing-route groups. Even with no shared words, hash collisions can
surface an unrelated note. Checking three records uses more context. This
exact template reader only measures evidence selection on these schedules.
It does not estimate language model accuracy or change default recall.

A separate proposal on each trial uses the [record filter](council.md#filtering-records-for-a-specific-task)
with a one-note budget. It checks the route prefix before ranking and copies
the first returned time. In each search mode, `filtered_first` gave 32 correct
times on scheduled routes and 64 abstentions on missing routes. Inspect
`filtered_hits` for the actual notes selected. This approach scans eligible
records and depends on a known format with one time per direction.

## Correct a fact without erasing its source

A later note about the same topic may describe a different event. BrainHouse
therefore requires an explicit link from the old fact to the new one. Use the
ID returned by `learn` in the same apartment.

```python
from tempfile import TemporaryDirectory
from brainhouse import Agent, House

with TemporaryDirectory() as root, Agent(House(root).apartment("planner")) as agent:
    old = agent.learn("The release date is Monday.")
    new = agent.correct_fact(old, "The release date is Thursday.")
    assert [hit["id"] for hit in agent.recall("release date")] == [new]
    versions = agent.fact_history(new)
    assert versions[0]["replaced_by"] == new
    assert versions[-1]["replaced_by"] is None
```

The operation inserts a new fact and a revision link in one SQLite transaction.
The replacement can form similarity links to other current records. It skips
its predecessor and all earlier versions. The revision chain records that
relationship separately. Existing similarity links are retained for history.
A second writer using an outdated ID receives `ValueError` and should inspect the
current version before deciding whether another correction is needed. Only
records of kind `fact` support correction. A replacement starts with fresh
energy. It does not inherit metadata from the earlier observation.

Normal recall excludes retired facts before encoding or ranking, including
during lexical fallback. If a writer corrects a fact during a search, the old
record is skipped at reinforcement time. A new search will see the replacement.
Calling `fact_history` on any version reads the complete chain in insertion order
without updating weights. Node counts and historical similarity links still
include the old versions. Corrections are **not deletion**.

An episode whose recorded proposal sources include a retired fact also leaves
normal recall. The same applies to episodes that cite that episode, recursively.
New similarity links skip these records. The check follows local IDs in
insertion order and leaves the original episode and its references intact.
Use [read_episode](council.md#inspect-the-original-recall) for historical review.

In an incomplete restore, a source ID can point to a missing record.
Recall also excludes episodes with such gaps or malformed reference lists
and follows the dependency chain through later decisions. This applies
even if no correction was recorded. A legacy episode with no source list
remains searchable. Its dependencies are unknown. An explicit empty list
means no records were reported. These checks cannot identify a different
record restored under the same ID. Keep each SQLite store intact and use
the correction and retirement methods for routine changes.

Repeated searches on one connection reuse the set of excluded episode IDs.
When a search only reinforces the returned records, the next search can
reuse that set while ranking with the updated weights. Extra writes,
including writes from triggers, and commits from other connections cause a
fresh check. Open transactions bypass the cache. Closing the connection clears it.

Semantic lookup also removes cached vectors for corrected facts, retired
decisions and their tracked dependents. If a correction commits during
filtering or encoding, the lookup repeats cache cleanup after the batch,
even when a uniqueness check declines the result. This keeps invalidated
vectors out of the connection cache. Historical text stays in SQLite.

This is conservative. Retrieving a fact does not prove it affected the decision.
Conversely, a date copied from a peer, a skill or an untracked older episode may
still appear after a correction. The filter cannot infer dependencies from text
or traverse another apartment. Correct each team's own records explicitly.
For proposals that should skip all historical episodes, use the
[record kind filter](council.md#choose-which-records-reach-a-proposal).

### Retire a decision in one apartment

Suppose support revises a capacity limit after the council votes. The servers
agent still has a copy of the vote based on its own unchanged evidence. Once
you confirm the vote is obsolete, use the ID from that agent's receipt.

```python
from tempfile import TemporaryDirectory
from brainhouse import Agent, House, run_council
from brainhouse.pilot import Reviewer, decide

with TemporaryDirectory() as root:
    house = House(root)
    with (
        Agent(house.apartment("support"), respond=Reviewer()) as support,
        Agent(house.apartment("servers"), respond=Reviewer()) as servers,
    ):
        limit = support.learn("Pilot capacity: 12")
        servers.learn("Pilot capacity: 25")
        vote = run_council("Pilot capacity", [support, servers], arbitrate=decide)
        support.correct_fact(limit, "Pilot capacity: 30")
        key = vote["episodes"]["servers"]
        assert servers.retire_episode(key)
        assert servers.read_episode(key)["retired"]
        assert not servers.recall("Pilot capacity", kinds=("episode",))
```

The first call returns true. Repeating it returns false. A missing ID or a
different kind raises `ValueError`. IDs are local and can coincide across
agents. Retirement is permanent in this apartment. It excludes the episode
and tracked descendants from recall and new similarity links. The original
text, sources, old links and other apartments remain intact. Independent
copies of the same text still qualify for recall.

Version 0.2.0 adds `fact_revisions`, `episode_retirements`,
[`council_rounds`](council.md#recover-after-a-restart) and a `nodes_by_kind` index on
open. The index lets SQLite find a small set of facts without reading every
episode. Existing records remain
available and require no conversion. Older clients ignore revision links and
may recall retired facts or decisions. Use readers that support these tables.

This design was informed by [temporal agent memory](https://arxiv.org/abs/2501.13956).
The chain captures when the application replaced a record. It does not infer
historical validity intervals from text.
