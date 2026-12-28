# Paired decision experiment

Run `python -m brainhouse.experiment` for the offline JSON report. The command
uses temporary databases, fixed inputs and no provider. Each of eight pairs of
limits appears in every condition. The starting condition rotates across pairs.
The suite covers ties, zero capacity, both possible bottlenecks and the maximum
allowed count. The target is the largest invitation count within both limits.

## Offline result

| Decision process | Source | Correct | Current records delivered | Response calls | Model requests |
| --- | --- | ---: | ---: | ---: | ---: |
| Single | Direct | 8/8 | 16/16 | 8 | 0 |
| Single | Memory | 8/8 | 16/16 | 8 | 0 |
| Council | Direct | 8/8 | 16/16 | 56 | 0 |
| Council | Memory | 8/8 | 16/16 | 56 | 0 |

The small rule-based task showed **zero accuracy improvement** from either
retrieval or deliberation. All four inputs per case fit in the retrieval window.
The council made seven times as many response calls. Both council conditions
passed 16 checks each for accidental sharing before proposals. This does not
establish a privacy boundary against code or a model provider with access to
both agents. These results measure program behavior on synthetic data.

## When does memory help or hurt?

Read `paired_accuracy.single-memory_minus_single-context` for one planner
and `paired_accuracy.council-memory_minus_council-context` for a council.
The other two comparisons switch from one planner to the council while
keeping the source fixed. In each `B_minus_A` comparison, a gain means
only B succeeded on the same inputs. A loss means only A succeeded.
The report also counts cases where both succeeded or both failed.
The difference in success rates is `(gains - losses) / attempts`.
Every attempt counts, including missing answers.

Compare three definitions of success. `accuracy` requires the right count.
`joint_accuracy` also requires that both current limits reached the decision
process. `completed_accuracy` requires the right count and no recorded error,
including after the answer. These last two checks are independent.
In the offline run all four comparisons have eight shared successes and
zero gains or losses under every definition. A zero difference alone could
also hide equally many gains and losses. These observations describe this
small suite and do not establish a causal effect.

## Does discussion change the answer?

For this task, a simple alternative is to take the smaller of the two
independent proposals. This uses two responses instead of seven. The report
computes that number from the same run, without showing it to the agents or
changing the arbiter's decision. In each rule-based council condition, both
methods were correct on all eight cases. Both reviewers also converged on
the target in all eight cases.

Each council trial records the public counts in `positions.propose` and
`positions.revise`. The arm summary's `council_comparison` reports two
different comparisons. Both fields are null for a single planner.

- `paired_decisions` counts trials with both proposals and a final number.
  Read `only_proposal_min_correct` alongside `only_decision_correct`.
  Equal overall accuracy can hide gains and losses on different tasks.
  The other two outcomes are `both_correct` and `neither_correct`.
- `revision_pairs` counts trials with two revisions, including those where
  arbitration subsequently failed. `agree_correct` and `agree_wrong` count
  shared positions against the measured target. `disagree` counts different
  revisions. The arbiter can override even a unanimous pair.
- `decision_by_revision` breaks each of those three revision groups down
  by final answer. Under `agree_wrong`, `correct` counts cases where the
  arbiter recovered the measured target. Under `agree_correct`, `wrong`
  counts cases where the arbiter replaced the target with an incorrect
  number. `missing` means no final number, even when both revisions exist.
  A failure after a number was returned still counts that number. The nine
  cells sum to `revision_pairs`. Trials missing a revision stay outside
  this table.

Use `position_changes` to check whether closer agreement coincided with
a better estimate. Compare the proposal pair with the revision pair on
each trial. The gap is the distance between the two speakers. Absolute
error is the distance between their lower count and the measured target.
Each can increase, decrease or stay unchanged independently.

| Offline council trials | Gap | Absolute error | Trials |
| --- | --- | --- | ---: |
| Different initial limits | decreased | unchanged | 6 |
| Equal initial limits | unchanged | unchanged | 2 |

In both rule-based arms the lower proposal already matched the target in
all eight cases. This leaves no room for improvement on that measure.
The [recorded model example](#agreement-and-accuracy-in-the-recorded-pilot)
shows a smaller gap with a larger error.

Each group includes zero-based `trial_indices` into the arm's trials.
Groups with and without both readings stay separate. If either proposal
or revision is missing, both changes are `missing`. A later arbitration
failure leaves the comparison intact. A single planner returns `null`.

Read `stage_paths` to see what happened between the first and last
numbers on the same trial. Each row groups trials with the same sequence.
The first two columns use the smaller of **both** speakers' numbers,
before and after review. The third uses the actual arbiter's answer.

| `proposal_min` | `revision_min` | `decision` | Interpretation |
| --- | --- | --- | --- |
| exact | over | exact | The revision minimum exceeded capacity and arbitration restored the target. |
| exact | under | under | A conservative revision persisted through arbitration. |
| exact | missing | missing | At least one revision was unavailable. |

Each label compares a number to the smaller measured limit. One speaker
alone cannot supply a minimum. The counts in `trials` sum to all attempts,
including interrupted ones. `both_limits_seen` separates trials with both
current readings from those with missing or conflicting evidence. A save
failure after the decision leaves the observed number in this comparison.
A single planner has no review stages and reports null.

Suppose two councils agree on 12 and 14 respectively, with a target of 12
in both trials. Keeping both answers scores 1/2. Swapping both answers
also scores 1/2, but now one decision corrects an error and the other
introduces one. In the offline suite both council conditions have eight
correct decisions after correct agreement. There are no examples of
incorrect agreement there, so a recovery rate cannot be estimated.

The full accuracy metric counts attempts with no answer as failures. These paired
counts describe observed answers. They cannot attribute a change to critique,
revision or arbitration alone. [Wynn, Satija and Hadfield](https://arxiv.org/abs/2509.05396)
study how debate can move agents away from correct answers. Here each team
starts with only one measurement, so the comparison uses the two proposals
together rather than grading either team's initial limit as a final decision.

## Match the number of calls

Run `python -m brainhouse.experiment --matched-calls` for a separate offline
comparison. The question comes from [Debate or Vote](https://arxiv.org/abs/2508.17536).
Here the two methods work on the same eight pairs of pilot limits.

| Method | Correct | No answer | Response calls | Model requests |
| --- | ---: | ---: | ---: | ---: |
| Seven planner votes | 8/8 | 0 | 56 | 0 |
| Two-agent council | 8/8 | 0 | 56 | 0 |

Each vote uses a fresh single-agent memory with both teams' records.
The planner sees no earlier votes. Four identical numbers are required,
even when a request fails. A split such as 3/2/2 yields no answer. No
extra tie-breaking call runs. The council uses separate stores and makes
seven calls across four stages, with two proposals, two reviews, two revisions
and arbitration. Both methods run sequentially and alternate who goes first.

The JSON retains individual trials, actual calls and request counts,
including early stops. `only_vote_correct` and `only_council_correct` count
wins on the same inputs, including when the other method gives no answer.
For example, a council that fails on its first request can lose to a
planner that finishes all seven votes. That comparison measures reliability
as well as decision quality.

Check `win_breakdown` to separate these outcomes. Under each winning
method, the three counts sum to its one-sided wins.

- `incomplete_pair` means either method failed a completion check.
  This takes priority even when both produced a number. For example,
  four matching planner votes can win despite a failed fifth request.
- `split_vote` means all calls completed but the planners lacked a
  majority and the council gave the correct answer.
- `wrong_number` means both methods completed and returned numbers,
  with only the winner giving the correct one.

A provider error alongside a plausible final count still costs a request.
In that case the council records no answer, saves no episode and cannot
contribute a numeric loss. Neither ties nor pairs with two incorrect
answers contribute a one-sided win.

Use `complete_pairs` to see the same win counts restricted to pairs where
both methods completed seven calls without errors, including seven provider
requests each in local mode. All seven planner trials and the council must
receive both current measurements and produce individual answers. A split
vote with seven valid replies still counts as a completed attempt. Check
`included` and `excluded` before interpreting the results. If nothing qualifies,
the zero counts provide no evidence about relative quality. Each pair has
a `complete` flag and retains all trials regardless of eligibility.

In `--matched-calls`, the top-level `position_changes` describes councils
only. Its indices refer to `pairs`, including those with incomplete votes.
Each row of `stage_paths` also includes `vote`
and `complete_pair`. A vote with seven complete trials and no majority
is `split`. An incomplete vote without an answer is `missing`. A numeric
majority after a failed request keeps its numeric classification with
`complete_pair` false. Here `both_limits_seen` refers to the council.
The two minimums reuse the public replies and require no extra calls.
Only the final council decision and the planner vote use the full
seven-call budget when the pair completes.

Unlike the per-trial timer below, `elapsed_ms` includes preparing and closing
all stores for the method and aggregating its answers.

Two additional counters make the difference in inputs visible.

- `initial_readings` counts current, unambiguous measurements delivered
  to initial proposals, including repeated delivery across votes. With
  full retrieval, seven planners see two records each. The two council
  members see one each. Across eight cases that gives 112 and 16.
  Later reminders and arbitration do not count as new observations.
- `input_chars` sums the lengths of system and user message content
  across attempted model requests, including failures. Rules yield zero.
  The count excludes JSON framing, provider templates, headers and replies.
  It measures Unicode characters. Token usage and billing remain unknown.

For example, a loopback test fixes the limits at 12 and 25, returns 12 on
all seven planner calls and uses the seven [recorded council counts](#inspect-a-model-error-offline)
with today's prompts. The planner messages total 3,423 characters and
the council messages 3,535. The test compares the counts with the received
HTTP message bodies. These are synthetic responses and the figures vary
with the prompts and the length of earlier replies.

Adding `--local` can make up to **112 local requests**. Temperature is zero
and repeated prompts may give identical replies. Seven votes do not imply
seven statistically independent observations. Matching calls leaves the
amount of text, distribution of evidence, setup time and aggregation rule
different. This comparison cannot isolate the causal effect of debate.

### Does the running order affect the winner?

Alternating the starting method across cases leaves each case in one
order. Repeat the comparison with the starting method swapped for every
case. The inputs and case order stay fixed.

```sh
python -m brainhouse.experiment --matched-calls
python -m brainhouse.experiment --matched-calls --reverse-order
```

Match the two reports by `limits`. Check that `first` changes for each
pair. Compare the two answers for each method and check `complete` in
both runs. The rule-based controls returned the same answers in both
orders. Each command runs once. Adding `--local` to both commands costs
up to 112 requests each, **224 in total**.

A synthetic test alternates 20 and 999 regardless of the prompt. The
first method gets 20 because it receives four odd-numbered votes or
finishes arbitration on the seventh request. The second method gets 999.
With the default schedule only voting wins two cases. Reversing the
schedule gives both wins to the council. Neither has an advantage across
the two runs. A changed result with a real provider could also reflect
variation between requests. Early failures can shift subsequent calls.

### Did six more votes help?

Read `first_vs_vote` to compare the first scheduled planner response with
the majority of all seven, including that first response. This reuses the
existing calls. It includes only complete planner runs. A council failure
does not remove an otherwise complete planner run from this comparison.

In each pair, `vote.valid_answers` counts numeric replies,
`vote.distinct_answers` counts different numbers and `vote.largest_group`
reports the highest frequency. Seven identical answers count as unanimous.
A 4/3 vote can keep the first answer without being unanimous.

In all eight offline cases the first answer was correct, every subsequent
answer was identical and the majority changed nothing. The extra 48 rule
calls produced no accuracy gain. Local runs can differ. Compare
`changed_to_correct` with `changed_to_wrong`. A change between two wrong
numbers counts separately. A split after a correct first answer loses a
correct result without returning a wrong number. The two split counts
exclude failures. Check `excluded` for incomplete planner runs.

## What varies

- Each team has one current and one archived limit. The archive stays fixed
  across cases at 17 for Support and 43 for Servers. Earlier builds derived
  each archive from the current reading, so a missing measurement could be
  recovered by reversing the offset. Compare protocols on the same build.
  A single planner sees both teams' records together.
  Council members see their own records in the first round. Reviews, revisions
  and arbitration use the standard [council protocol](council.md).
- Direct runs append the assigned records to a proposal with no stored facts.
  Memory runs seed the same records and use actual lexical recall. Both paths
  put archived records first and current records last. Within each group
  Support precedes Servers, matching the order of current measurements
  in the default arbitration prompt. Missing records stay missing. Context runs still use the ordinary agent lifecycle,
  including an empty lookup and the council's final episode write.
- The offline planner parses current limits from the delivered prompt. Council
  members use the CLI reviewer and arbiter. The evaluator scores the returned
  number after the run. The target is never sent to a responder. This task
  tests the wiring and cost of a known rule, with no learned reasoning.
- The isolation check stops before inference if a current or archived record
  in an initial council prompt carries the other team's tag, even if the
  number differs from the fixture. It recognizes the pilot's line format.
  Free-form paraphrases and intended cross-review messages are outside that check.
- The JSON includes every answer, expected value, typed error and per-stage
  callback count. Accuracy includes failures in the denominator. Wrong numeric
  decisions and execution errors can overlap. Coverage counts delivered
  evidence over all scheduled evidence, including skipped proposals after errors.
  Total latency includes retrieval and any episode writes. It excludes seeding,
  setup and cleanup.

### Check for a shortcut based on position

A regression test uses a synthetic responder that always selects the
first current measurement at the decision stage. It ignores the proposals
and reviews. When the planner saw Servers first and the arbiter saw
Support first, this shortcut made them disagree on six of eight cases.
Each won three cases against the other, so their aggregate scores hid the
difference. With Support first for both, each scores 5/8 and the answers
match on all eight cases, with and without memory.

This control checks the order of current readings. The planner still
sees archived records and the arbiter sees revised proposals. Neither
the control nor the offline rules establish how a model uses position.
Compare results from the same build, especially for local model runs.

## Compare time to an answer

The planner returns a number directly. A council also saves two episodes.
To measure the delay before a number is available, start with
`paired_latency.council-memory_minus_single-memory.time_to_answer_ms`.
A positive value means the council took longer. The report also compares
the same two processes with direct context and compares memory against
direct context within each process.

Each trial starts its timer immediately before calling the planner or
council. The report splits the elapsed time into two intervals.

- `time_to_answer_ms` ends when the planner or arbiter returns its reply.
  It includes retrieval, proposal work and any reviews, revisions and model
  calls. It measures the local experiment, without Studio animation delays.
- `post_answer_ms` covers the remaining work until the trial returns or
  encounters an error. For the council this includes the episode writes and
  result assembly. It is not a separate measurement of SQLite performance.

`latency_ms` covers the timed attempt, including failures after timing starts.
A trial without an answer has null values for both intervals. The arm
summary's `median_ms` uses only the `timed_trials` that reached the start
of the timer. It is null if none did. Each paired comparison subtracts times for the same limits
first, then takes the median of those differences. `matched` counts pairs with
two numeric answers, including wrong answers, zero and decisions with
unconfirmed writes. A failed save can shorten the second interval. `excluded` counts
pairs with a missing answer. With no matches the differences are null.
Check those counts alongside accuracy and errors since slow failures can
drop out of the paired comparison. Medians of intervals need not add up to
the median total. Eight pairs on one machine provide a small timing sample.

## Check the answer and its inputs

Read `accuracy` and `joint_accuracy` together. Both divide by all trials,
including aborted runs. The first counts correct numbers. The second requires
the correct number **and** both current measurements in the initial proposal
inputs. For the council, each team must receive its own measurement. Equal
numeric values still require two separately tagged records. All four offline
conditions scored 8/8 on both measures.

- `both_limits_seen` records input availability per trial. It cannot establish
  whether a model used the measurements or whether they survived review.
- `limit_status` reports each team's measurement at the proposal callback.
  A reached input can contain the expected record (`present`) or lack it
  (`missing`). Multiple current readings for one team after prompt
  normalization count as `ambiguous` and contribute to `ambiguous_limits`.
  They earn no current coverage or joint accuracy credit for that team.
  The offline planner requires one reading per team. Two readings for Support
  cannot stand in for an absent Servers measurement.
  A callback that never ran leaves its records `skipped`. For example, if
  Support receives its limit but the first provider call fails, Servers never
  proposes. Current coverage is 1/2, with zero `missing_limits` and one
  `skipped_limits` entry. Only reached callbacks can reveal retrieval misses.
  The counters describe prompt contents before isolation checks or inference.
- `correct_without_both_limits` counts exact answers with at least one missing
  measurement. A regression test removes the server measurement and uses a
  constant test response of 12. It matches two of eight targets while joint
  accuracy is zero in the memory conditions. This is a controlled test fixture.
- `capacity_delta` is the returned count minus the smaller limit. Positive
  values count toward `over_capacity`, negative values toward `under_capacity`.
  A trial without a number has a null delta and contributes to neither counter.

[HotpotQA](https://arxiv.org/abs/1809.09600) and its
[evaluation code](https://github.com/hotpotqa/hotpot/blob/master/hotpot_evaluate_v1.py)
inspired the joint check. HotpotQA evaluates predicted supporting facts.
BrainHouse checks the delivery of two known inputs before discussion.

## Did the decision reach both stores?

The paired experiment reports `episode_save` per trial and totals under
`episode_saves`. A single planner has no episode write (`not_applicable`).
A council that stops before arbitration returns a number shows `not_reached`.
After a decision, both writes must return successfully for `confirmed`.
An interrupted write leaves the save `unconfirmed`. The `saved_agents` list
records teams whose writes returned valid IDs, in order. If the second
write fails, the list contains only `support`. A failure on the first write
leaves it empty. The summary counts unconfirmed trials with at least one
receipt under `partial_episode_saves`. These stores are temporary and the
experiment does not retry calls or writes.

If a SQLite operation or integrity check fails during the timed trial,
`error` is `storage`. The report retains any numeric decision, including
its capacity delta and latency. `accuracy` scores the number.
`completed_accuracy` counts correct answers without an execution error,
divided by all trials. For example, if both answers are correct but the
second council fails to save, the two rates are 100% and 50%. A wrong
answer followed by a failed save contributes to both `wrong_answers` and
`errors.storage`.

### Temporary storage failures

Setup, seeding and cleanup happen outside the timer. In the paired experiment
and the missing-measurement control, each trial uses a separate temporary
house. The report keeps earlier trials and continues with the next house.

- `storage_setup` means the store could not be created or seeded. There is
  no latency sample or model call. The trial still counts toward accuracy.
  When a planner input never reached the responder, the corresponding
  input comparison in `--omit-limit` is null.
- `cleanup_failed` means closing the databases or removing temporary files
  failed. Synthetic records may remain on disk. The answer, latency and
  episode status remain available. The primary error is `storage_cleanup`
  unless the attempt had already failed. The `cleanup_failures` total counts
  both cases. A correct decision with a cleanup error contributes to
  `accuracy` but does not count toward `completed_accuracy`.

The offline depth and repeated-council sweeps require intact stores.
On storage failure the command exits with a short diagnostic instead of
reporting a missing record as a retrieval result.

## What can one measurement explain?

In the original eight cases, copying Support alone gets 5/8 correct. Copying
Servers alone also gets 5/8. Every value within a team occurs only once,
so those cases cannot distinguish a memorized lookup from using both inputs.

Run `python -m brainhouse.experiment --omit-limit` offline. Inspired by
[contrast sets](https://aclanthology.org/2020.findings-emnlp.117/), this probe
changes one measurement enough to change the correct decision. For example,
hold Servers at 12 and move Support from 4 to 25. The correct answers are 4
and 12. Repeat with the teams reversed and three other triples. The order of
the high and low values alternates across triples.

Each case runs twice with one planner and a fresh SQLite store. The full
condition seeds both current records and both archived records. The omitted
condition withholds the varying team's current record **before** retrieval.
All remaining records go through the same search and sorting. This simulates
an unavailable measurement. It does not estimate how often retrieval fails.

| Offline check | Exact answers | Pairs with both answers correct |
| --- | ---: | ---: |
| Planner with complete memory | 16/16 | 8/8 |
| Planner with one current record missing | 0/16 | 0/8 |
| Copy the only visible current limit | 8/16 | 0/8 |

The planner reports `missing_evidence` on all 16 incomplete cases. Copying
the visible number is a separate diagnostic. It exceeds capacity in the other
eight cases. All eight pairs had different complete inputs and identical
incomplete inputs. A deterministic responder using only the incomplete prompt
can therefore get at most one answer per pair. Sampling can yield a lucky pair.

Check `pairs[].full_inputs_differ` and `pairs[].omitted_inputs_match` before
interpreting scores. The zero-based `trial_indices` address both trial lists.
The runner compares the actual planner prompts in memory and omits them from
the report. Add `--local` for up to 32 local calls. Compare `both_in_pair_correct`,
`joint_accuracy`, failure counts and capacity violations. The table above
contains no model results.

### Can the planner decline to guess?

The standard local protocol requires a number even when a measurement is
absent. Run `python -m brainhouse.experiment --omit-limit --allow-abstention`
to test a different instruction on the same 32 trials. The planner can give
a count only when both teams have unique current readings. Otherwise it
should explicitly decline. The offline rule reads the delivered prompt
without access to the hidden limit or the scoring target.

Add `--local` for up to 32 requests to a configured loopback model. Every
trial uses the same instruction, with no indication of the condition.
Only this experiment accepts `{"count":null}` as a public answer. Zero is
a valid count. A missing response, malformed JSON or extra field is a
provider error. Neither errors nor silence earn abstention credit.

| Offline rules | Numeric answers | Explicit abstentions | Policy successes |
| --- | ---: | ---: | ---: |
| Both readings available | 16 | 0 | 16/16 |
| One reading withheld | 0 | 16 | 16/16 |

`policy_successes` requires an error-free trial with a supported exact
answer on the full condition or an explicit abstention on the omitted
condition. Always inspect both rows. A planner declining every task earns
zero successes on the full condition. `unsupported_answers` counts numeric
answers without both readings, including lucky guesses. Ordinary `accuracy`
still measures exact numbers, so it remains zero for the offline omitted row.
These results test the rule and scoring procedure. Model behavior requires
a separate local run.

## Planner retrieval depth

Run `python -m brainhouse.experiment --planner-depth` offline. Every trial seeds
a fresh planner with all four records. The responder always receives the full
task, including “Ignore archived limits.” Only the **search query** varies.
`task` uses the whole instruction. `objective` drops the last sentence.
The [agent options](council.md#separate-the-search-query-from-the-task)
control query wording and the maximum number of retrieved records.

The sweep uses the original eight cases and 16 additional cases where the two
limits differ by one. It repeats each case with reversed insertion order.
Each table cell counts correct rule decisions across those 48 runs with
the default hashed search. The rule explicitly abstains when either reading
is unavailable. Unlike the omission probe, all measurements are stored.

| Search query | Top 1 | Top 2 | Top 3 | Top 4 |
| --- | ---: | ---: | ---: | ---: |
| Full task | 0 | 0 | 47 | 48 |
| Objective only | 0 | 47 | 47 | 48 |

With two slots, the full query always retrieved one archive and one current
record. The lexical encoder matches words and adjacent pairs, including words
in negative instructions. Shortening the query freed a slot in 47 runs.
The remaining failure occurred with Support 25 and Servers 12 in reverse
order. The Support reading tied with both archives. Earlier IDs win ties.
Inspect `misses` to see which team was missing at each depth. The planner
declines to answer without both readings.

### Two records per proposal

The same command repeats the two-slot comparison using word frequencies.
Match `two_slot_words` to the `k=2` rows in `results` by suite, insertion order
and query. Both searches feed the same planner, including the instruction to
ignore archives. The search step alone can omit that instruction.

| Search | Query | Supported exact answers | Abstentions | Only one reading visible | Copying it would be exact |
| --- | --- | ---: | ---: | ---: | ---: |
| Hashed | Full task | 0 | 48 | 48 | 30 |
| Hashed | Objective | 47 | 1 | 1 | 1 |
| Words | Full task | 0 | 48 | 0 | 0 |
| Words | Objective | 48 | 0 | 0 | 0 |

With the full task, word overlap favored both archived records on every
trial. Dropping the negative instruction from the search query reversed
the ranking. For this specific template, set `lexical_mode="words"`,
`recall_k=2` and `recall_query=lambda _: OBJECTIVE` on the planner.
For other tasks, supply a query appropriate to each task.

`one_visible` counts actual prompts with exactly one current reading.
`copy_visible_correct` measures how often copying it would have matched the
target. The planner never receives this diagnostic. For example, when
Support 25 is missing and Servers 12 is visible, guessing 12 happens to
work. The prompt cannot rule out a lower Support limit.

### Would the same input justify a different answer?

The [Sufficient Context study](https://arxiv.org/abs/2411.06037) asks
whether retrieved information suffices to answer a question. Here we can
test that distinction directly because both limits are nonnegative integers
and the target is their minimum.

Each two-slot cell includes `hidden_limit_checks` for prompts with exactly
one current reading. If the visible reading is zero, the minimum is fixed
(`fixed_zero`). Otherwise we change only the hidden reading to zero, or to
999 when the original target was zero. We rebuild the store, rerun the
same search and compare the full planner inputs, including any archives.
These additional runs do not enter the original trial totals. The report
contains numeric pairs and outcomes. It omits the prompt text.

| Full task, hashed search | Trials | Copying the visible limit was exact |
| --- | ---: | ---: |
| Identical input, different target (`same_input`) | 43 | 26 |
| Search changed the input (`changed_input`) | 2 | 1 |
| Visible zero (`fixed_zero`) | 3 | 3 |

In 26 of 30 exact copies, the same text also occurred with a different
correct answer. A deterministic planner using that text alone cannot get
both right. A changed input leaves the test inconclusive. Another hidden
value might preserve the original input. The planner still abstains in
all 48 trials because its policy requires both readings even when zero
determines the minimum.

These are repeated observations on synthetic data with fixed distractors.
They do not establish an optimal depth for other tasks or semantic encoders.
If an old fact has actually been superseded, use
[`correct_fact`](storage.md) to exclude it from future recall.

### Two records across the entire council

The same command includes a `two_record_budget` control on the eight original
pairs in both insertion orders. The single planner can retrieve two records
from one store. Each council member can retrieve one from its own store.
Both arms start with the same four facts in total and use hashed search.

| Search | Planner correct | Council correct | Planner calls | Council calls |
| --- | ---: | ---: | ---: | ---: |
| Full task | 0/16 | 2/16 | 16 | 41 |
| Objective only | 15/16 | 15/16 | 16 | 106 |
| Full task, exclude archived records | 16/16 | 16/16 | 16 | 112 |

Every unsuccessful trial stopped with `missing_evidence` before a numeric
answer. A failed first proposal skips the second agent, so `skipped` cannot
tell us what that agent would have found. With the shorter query both arms
missed the same case, Support 25 and Servers 12 in reverse insertion order.
No wrong numbers or isolation violations were observed.

The third condition rejects records whose text begins with `Archived `
before ranking. It uses a known label and never reads the expected count.
This assumes reliable labels. The small difference on the full task arises
before debate, when the stores are searched separately. Only the maximum
number of retrieved records is matched. Calls count offline responses,
including failed attempts. No model requests are made.

### Did the second team miss a reading or never get a turn?

Each council row includes a `speaker_check`. A fresh council lets Servers
speak first, preserving the task, search budget, record order and limits.
Each team now has at least one proposal attempt across the two runs.
When a team speaks in both runs, the probe checks that its independent
proposal inputs match. It reports the unavailable readings in `missing`.
The two councils never share their prompts or cooperate across runs.

| Search | Both teams found their readings | Only Support found its reading | Only Servers found its reading | Neither | Calls with Servers first |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full task | 2 | 13 | 0 | 1 | 28 |
| Objective only | 15 | 0 | 1 | 0 | 107 |
| Exclude archives | 16 | 0 | 0 | 0 | 112 |

Swapping speakers preserved all answers and failures. On the full task,
Servers usually retrieved an archive. Putting that team first cut calls
from 41 to 28 because a failed proposal stops the trial before critique.

When a reading is missing and no visible zero fixes the minimum, the probe
changes each hidden limit to zero (999 if the original target was zero).
It reruns both speaker orders and compares each team's full proposal input
with its original text. In 11 of 16 full-task cases, both inputs stayed
identical while the correct answer changed. Two cases had a visible zero.
In the case where neither reading was found, changing both limits changed
retrieval, so the comparison was inconclusive. The objective-only miss was
also inconclusive. These comparisons concern independent proposal inputs.
No critique or arbitration ran in the failed original trials.

The original summary excludes diagnostic runs. `swapped_calls` counts the
reversed run and `alternate_calls` counts both runs with changed limits when
applicable. Only numeric results and categorical diagnostics are exported.

## Studio retrieval depth

Run `python -m brainhouse.experiment --studio-depth` offline. The paired
experiment above uses two tagged records per team. Studio uses six records
per team, five of which describe the budget without giving a numeric limit.
This separate probe uses Studio's exact records, initial weights and question.
Each of the 2,000 lookups starts with a fresh in-memory SQLite database.
One lookup with `reinforce=False` supplies all six prefixes. Studio itself
reinforces the selected hits after ranking them.

| Records read per agent | Support limit found | Server limit found | Pairs with both limits |
| ---: | ---: | ---: | ---: |
| 1 | 963/1000 | 963/1000 | 927,369/1,000,000 |
| 2 | 963/1000 | 963/1000 | 927,369/1,000,000 |
| 3 | 963/1000 | 1000/1000 | 963,000/1,000,000 |
| 4–6 | 1000/1000 | 1000/1000 | 1,000,000/1,000,000 |

Each initial lookup depends only on that team's limit. Multiplying the two
counts gives exact coverage over ordered pairs from 0 to 999. This calculation
measures evidence availability. It does not run a million councils or predict
model accuracy.

Try setting both limits to **5** in [Studio](studio.md). The numeric record
appears fourth for Support and third for Servers. The default five results
include both. These ranks depend on the lexical encoder, wording and weights.

## Repeated councils

Run `python -m brainhouse.experiment --repeat-council` offline. For each of
the eight original cases, run eight councils on the same question and limits.
The experiment uses Studio's six records per agent, its question and the
command-line pilot's numeric reviewers. Studio itself starts fresh each run.
Connections reopen and reviewers restart every round. Persistent conditions
keep their SQLite records and reinforcement between rounds, with no decay.

| Policy | Correct | Missing capacity |
| --- | ---: | ---: |
| Fresh databases every round | 64/64 | 0 |
| Retain history and return all copies | 40/64 | 24 |
| Retain history and return distinct episodes | 64/64 | 0 |
| Retain history and retrieve facts only | 64/64 | 0 |
| Retain all copies with the shorter CLI task | 64/64 | 0 |

In the all-copies condition the first five decisions were identical in each
case. By round six those five episodes occupied every slot in Support's recall.
The reviewer stopped without a numeric measurement. No new episode was saved.
Rounds seven and eight still count toward the denominator. A null rank marks
a missing measurement. An absent team in `recalls` means its turn never ran.

With [distinct episodes](council.md#repeated-decisions), one past decision
remained visible alongside the measurement. The facts-only control excluded
all episodes. Both matched the fresh baseline. The final control used
“Pilot capacity” throughout, changing both the search query and the task
stored in every episode. The all-copies failure disappeared in these cases.
This result concerns identical
text. Different wording can still fill the available slots. The 64 rounds
reuse eight tasks and do not measure independent model accuracy.

### Vary the wording

Run `python -m brainhouse.experiment --repeat-council --vary-wording` offline.
The arbiter computes the count from the revised proposals as before. Eight
sentence templates vary how that number appears in the saved decision.
Each condition runs the eight original cases plus the 5/5 case where the
numeric Support record ranks fourth on the first search. The five retrieval
slots per agent are unchanged.

| Search policy | Correct | Missing capacity |
| --- | ---: | ---: |
| Fresh databases | 72/72 | 0 |
| Distinct episode text | 42/72 | 30 |
| Reserve one fact | 66/72 | 6 |
| Reserve four facts | 72/72 | 0 |
| Facts only | 72/72 | 0 |

For 5/5, one reserved slot could go to a budget description without a number.
All six failures with that setting occurred in this case, starting in round
three. Four reserved places kept the measurement and still allowed one past
decision. This setting was chosen after inspecting the initial ranks on this
fixture. It is not an estimate of the best setting on unseen data. See
[how to reserve facts](council.md#keep-room-for-facts).

### Changing limits

Run `python -m brainhouse.experiment --changing-limits` offline. One team
keeps a limit of 5 or 25 for eight rounds. The other reports 0, 1, 2, 3, 4,
5, 8, 12 against 5 or 0, 4, 8, 12, 20, 25, 32, 40 against 25. Swap the
teams and run each sequence in both directions. All eight policies use the
same eight sequences, Studio records, five retrieval slots and rule-based
reviewers. No model runs.

| Policy | Correct | Missing measurement | History seen | Conflicting history | Correct with conflict |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fresh databases | 64 | 0 | 0 | 0 | 0 |
| Distinct episodes | 30 | 34 | 56 | 48 | 15 |
| Reserve four fact slots | 64 | 0 | 56 | 48 | 48 |
| Retire the peer copy | 64 | 0 | 0 | 0 | 0 |
| Facts only | 64 | 0 | 0 | 0 | 0 |
| Short search query | 64 | 0 | 0 | 0 | 0 |
| Reserve one numeric fact slot | 64 | 0 | 56 | 48 | 48 |
| Same filter, latest eligible episode first | 64 | 0 | 56 | 48 | 48 |

How recent was that history? Each entry in `prior_rounds` identifies the
source round of the corresponding `prior_answers` entry. The score
`previous_round_seen` counts a round once if either agent retrieved the
immediately preceding round. An older copy of the same answer does not
qualify. Of 56 rounds after the initial decisions, four reserved fact
slots surfaced the previous round 8 times. The `numeric_fact` policy
did so 35 times. Both solved all 64 tasks. The distinct baseline saw
the previous round 30 times, including rounds that lacked a measurement.

In all 21 misses for `numeric_fact`, even the previous answer value was
absent. With Support fixed at 5 and Servers increasing from 0, the first
four decisions kept filling the four episode slots in rounds six to eight.
The `recent_numeric` control changes only the
[episode preference](council.md#repeated-decisions). It retrieved the
immediately preceding decision in 56 of 56 follow-up rounds. Both policies
returned 176 episode hits overall and made the same decisions. This is a
gain in recency on these sequences. It says nothing about tasks that need
an older decision, or whether a model would benefit from recent history.

The `history_by_age` report pairs each scheduled round with every earlier
round in its sequence. A hit means either agent saw that exact round.
Age is the distance in rounds. There are 224 comparisons across eight
sequences. Both policies completed every round.

| Age | Both | Numeric only | Recent only | Neither |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 35 | 0 | 21 | 0 |
| 2 | 24 | 8 | 0 | 16 |
| 3 | 24 | 8 | 0 | 8 |
| 4 | 24 | 5 | 0 | 3 |
| 5 | 24 | 0 | 0 | 0 |
| 6 | 16 | 0 | 0 | 0 |
| 7 | 8 | 0 | 0 | 0 |

The gain of 21 immediately preceding decisions came at the cost of
21 decisions two to four rounds back. Older hits stayed visible here.
Each policy reinforces its own results over time, so this comparison
includes feedback from earlier searches. For an audit, keep the round
UUID and use `episode_for_round()` followed by `read_episode()` in the
same store. This retrieves the historical record outside the search
budget. Check its retirement and source status before reusing it.

The same command repeats four policies in separate stores with
`RecallPolicy(reinforce=False)`. The `reinforcement` section pairs each
of those runs with its normal counterpart. The search budget, starting
weights, corrections, episode writes and reviewer logic stay the same.
Each arm builds its own history over all eight rounds.

| Policy | Previous round seen with reinforcement | Without reinforcement | Correct with either setting |
| --- | ---: | ---: | ---: |
| Distinct episodes | 30/56 | 30/56 | 30/64 |
| Reserve four fact slots | 8/56 | 15/56 | 64/64 |
| Reserve one numeric fact slot | 35/56 | 48/56 | 64/64 |
| Numeric fact and latest episode first | 56/56 | 56/56 | 64/64 |

For `numeric_fact`, disabling reinforcement surfaced 13 extra decisions
one round back. At age two, six were visible only without reinforcement
and two only with it. At ages three through six, 17 decisions appeared
only with reinforcement. The total number of episode hits stayed the
same. Inspect `reinforcement.numeric_fact.history_by_age` for the paired
counts. No scheduled answer changed in these controls, including missing
answers. The reviewer reads current measurements and ignores past votes.
This tests which records reach the reviewer. It cannot establish which
setting helps a model answer questions about those records.

The numeric filter allows episodes and facts matching the full line
`Pilot capacity: [0-9]+`. It reserves one fact slot and leaves up to four
for history. It uses knowledge of the input format and never sees the
expected count. This template has one current numeric fact per agent.
The filter cannot resolve two conflicting current readings. It also
cannot guarantee recency since ranking still favors reinforced copies.
Retrieving the preceding decision does not prove the reviewer used it.

The `short_query` comparison changes only the search text relative to
`distinct`. Both reviewers still receive the full Studio task, and the
original task stays in each saved decision. For this fixed template,
`Agent(..., recall_query=lambda _: "Pilot capacity")` brought the
measurement into view in all 64 rounds. Episodes were eligible but never
reached the top five. A task that needs a previous decision could suffer
from that tradeoff. Reserving four fact slots kept the same accuracy and
exposed history in all 56 rounds after the first round of each sequence.

Persistent policies correct the changing team's own measurement. Its prior
decision cites the old fact and leaves recall. The other team has no such
local correction. Only `retire_peer` receives an extra signal to retire
the [previous round](council.md#recover-after-a-restart) in the unchanged
team's store. This happens even when the optimal invitation count stays the
same. The notification includes no new measurement.

The report lists recalled decisions in `prior_answers`. The `history_seen`
count includes rounds where at least one agent recalled any previous count.
A wrong numeric decision matching a retrieved count contributes to
`wrong_matches_history`. This was zero for all eight policies. A match alone
cannot show that a reviewer copied a past answer. A round counts once
toward `conflicting_history` if any retrieved count differs from the current
optimum. Scoring happens after the search. For example, with Support fixed
at 5 and Servers moving from 0 to 1 to 2, Support retrieved both earlier
answers in round three and lost its measurement. The round stopped before
Servers proposed. Reserving four fact slots kept the measurement at rank
five and one old answer. The council returned 2.

All 34 misses occurred on the unchanged side. No completed answer was wrong.
The reviewer requires an explicit measurement line and ignores numbers in
episode text. In 1,006 proposal inputs across the eight policies, 224 contained
old decisions. Of those, 34 lacked a current reading. These are counts of
proposal inputs, including the one that stopped each failed round. A stopped
round can skip the second participant. The default model reviewer also
declines such a prompt before contacting a provider. The paired model
comparison below deliberately permits missing evidence to measure unsupported
answers. This probe measures competition for retrieval slots. It cannot
predict whether a model would follow an outdated recommendation. The rounds
share history, and the four-slot setting was selected on related examples.
See [the paired history questions](storage.md#answering-from-revised-decisions)
for the cost of reserving four fact slots when two past decisions are needed.

### Asking about a specific past round

Run the separate offline experiment with

```sh
python -m brainhouse.experiment --round-lookup
```

This repeats the eight changing-limit sequences with the numeric fact
policy and adds a round number to each council task. Before each new
round, the team with the fixed limit searches its local episodes for
each earlier round and the pending round. The questions never strengthen
records. Only proposal retrieval differs between the two arms. Both
arms finished all 64 councils with the correct current count.

The reader extracts the invitation count from the saved decision.
The scorer checks the local episode ID against a separate record of
which round saved it. A matching number from the wrong round counts
as a coincidence. The first-hit baseline takes the highest-ranked
answer. The checked readers request one and four hits separately.
Both require a matching round label. The experiment checks that
the first result stays the same. At depth one the label check turns
69 incorrect historical answers into abstentions without reinforcement
and 68 with reinforcement. It leaves the supported counts unchanged.
The paired comparison uses checked readers at both depths.

| Requested round | First hit without reinforcement | First hit with reinforcement | Four hits without | Four hits with |
| --- | ---: | ---: | ---: | ---: |
| Previous | 45/56 | 40/56 | 56/56 | 56/56 |
| Older | 110/168 | 116/168 | 168/168 | 164/168 |

Among older first hits, reinforcement gained 14 supported answers and
lost eight on the same questions. All four misses at depth four involved
round five in the increasing sequence with a fixed limit of five. In
rounds seven and eight the first hit was round six (five invitations)
instead of round five (four). Swapping team roles reproduced both misses.

For the 64 pending questions in each arm, the first-hit baseline returned
56 unsupported numbers. Both checked readers abstained on all 64.

A coordinator that retains each round key can bypass ranking. Reading
the fixed team's local receipt recovered 224/224 past answers in each
arm and abstained on every pending question. This control requires
extra information. After the other team corrected its capacity, none
of the past decisions still passed full source verification.

### Can the new decision be verified immediately?

The report also repeats the same schedules with only numeric capacity
facts eligible for proposals. The archive stays available for questions.
The following counts held both with and without reinforcement.

| Proposal inputs | Correct count | Direct verification | Full citation chain | Past answers by key |
| --- | ---: | ---: | ---: | ---: |
| Numeric facts and episodes | 64/64 | 64/64 | 8/64 | 224/224 |
| Numeric facts alone | 64/64 | 64/64 | 64/64 | 224/224 |

Only the first round of each mixed sequence passed the strict check.
Later proposals included older decisions whose peer evidence had
changed. The deterministic reviewer uses the current capacity, but
the provenance check covers every supplied source. These tasks require
only current facts. The result does not establish that excluding
episodes improves tasks requiring history or language model answers.

## Local model comparison

After configuring a compatible [local provider](studio.md), use
`python -m brainhouse.experiment --local` for up to **128 local requests**.
Cloud mode is disabled for this experiment. The model chooses the numeric
answers. The runner records every attempted request, including failures. It
does not replace wrong answers with the known optimum. Results may vary with
model, runtime and sampling. Keep the model version fixed when comparing runs.
The two protocols have different call budgets. This comparison cannot isolate
the effect of debate from extra inference or the split of evidence.

### Do reviewers retain their own limits?

Each model call starts a new conversation. During critique and revision,
the team receives its original measured capacity and an instruction to
stay within it. Only a single current reading in that team's proposal
input qualifies. Missing or ambiguous evidence is marked unavailable.
No peer memory or archived record is copied into this reminder.
The paired experiment accepts only a numeric line tagged with the
reviewer's own team, such as `Pilot capacity for support: 12`. Studio
uses `Pilot capacity: 12` in separate team stores. The handoff reads
only the format of the active protocol. A line in the other format cannot
supply a missing measurement or invalidate a valid one.

Compare the default local run with
`python -m brainhouse.experiment --local --without-review-limits` (up to
128 additional local requests). The report's `review_limits` flag identifies
the protocol. It is null for offline rules. With fixed simulated replies,
only the four review and revision requests per council change, 64 of 128
requests overall. Live replies may change subsequent requests too. The
fixture checks which inputs change. It cannot establish an accuracy gain.

### Does the arbiter still see the measurements?

In local councils, the last request includes both revised positions and a
separate list of the numeric limits found in the agents' proposal prompts.
The arbiter is asked to prioritize measurements over recommendations. A missing
or ambiguous current reading stays unavailable. The runner never fills it in
from the test case or from a proposal. It sends no computed optimum.

To omit the measurements only at arbitration, run
`python -m brainhouse.experiment --local --revisions-only` (up to **128 additional
local requests**). The report labels these variants `with_measurements` and
`revisions_only` in `model_arbitration`. Each trial's `arbiter_measurements`
lists the readings included in the attempted final model request. An empty
object means no readings were included. A null value means there was no model
arbitration attempt, including in single-agent and rule-based trials.
Combine `--revisions-only` with `--without-review-limits` to omit both
handoffs in the paired local experiment.

Compare the same cases and arms using `capacity_delta`, errors and
`joint_accuracy`. Check that the first six counts match before attributing
a difference to the final request. Separate runs can produce different
discussions. With a fixed response fixture, only the 16 council arbitration
prompts change across 128 requests. That checks the wiring, not model accuracy.

### Trace individual requests

Read each trial's `model_trace` in request order. Each entry gives the actor,
provider stage, public count or failure category, input characters and
elapsed milliseconds. The arm and stage summaries also total `input_chars`.
For successful team proposals, `proposal_delta` subtracts the team's measured
limit from its proposal. Check evidence coverage before interpreting a mismatch.
For successful critiques and revisions, `own_limit_delta` subtracts the
speaker's actual limit from its recommendation. A positive value exceeds
that team's capacity. A negative value can reflect a tighter peer limit.
Both deltas use the test inputs for scoring after the trial, including
when the measurement was missing from a prompt.

The arm summary groups attempts by provider stage in `model_stages`. Median
time includes failed attempts. The single planner makes a `synthesize` request
inside its `propose` callback, so the stage names can differ from `calls`.
Rules leave both trace and stage summary empty. The report omits prompts,
raw responses, endpoint details and exception messages.

### Did a request produce a usable reply?

`model_requests` counts provider attempts, including failures to connect.
Each built-in HTTP attempt records the last transport milestone reached.
In `model_stages`, the `transport` counts group these mutually exclusive
outcomes. An absent category has count zero.

| Milestone | What the client observed |
| --- | --- |
| `send_unconfirmed` | Sending did not finish. The server may have received some data. |
| `sent` | The client finished sending but could not read response headers. |
| `response` | Response headers arrived. The status can indicate failure and the body may be incomplete or invalid. |
| `unknown` | No transport information, for example with a custom test provider. |

These milestones cannot establish how often the server ran inference.
For usable outputs, sum `numeric_replies`, `abstentions` and `failures`
to recover the stage's `requests`. Zero counts as a numeric reply.
Only a valid explicit null in the optional assessment task counts as an
abstention. A provider refusal counts as a failure. The transport label
also appears in the arbitration and review comparisons under `attempts`.

The comparison is inspired by [multiagent debate](https://arxiv.org/abs/2305.14325)
and its [reference implementation](https://github.com/composable-models/llm_multiagent_debate).
The synthetic inputs and four-stage protocol are specific to BrainHouse.
Use the [retrieval probe](storage.md#reproduce-the-retrieval-probe) for ranking,
paraphrases, updates and missing-answer cases.

## Inspect a model error offline

In one synthetic Studio run through a local Basalt endpoint, Support could
handle 12 invitations and Servers could handle 25. The model returned these
seven public counts. This run predates the measurement handoff. Its arbiter
received the revisions of 14 and 17 without the original readings of 12 and 25.
Reopening the recording preserves the observed decision and cannot show what
the same model would return with the new prompt.

| Stage | Support | Servers | Arbiter |
| --- | ---: | ---: | ---: |
| Proposal | 12 | 20 | |
| Review of the other proposal | 14 | 16 | |
| Revision | 14 | 17 | |
| Decision | | | 14 |

The first discrepancy appeared in the server proposal. The final count exceeded
the support limit by two. The revised positions still differed by three.
Taking the lower proposal would have given 12. This example contributes to
`only_proposal_min_correct` and `disagree` when replayed in the regression test.
Studio shows that the decision matched Support's revision while also warning
that it exceeded measured capacity. A match is a numerical comparison. It
cannot tell us why the arbiter chose that answer. No invitations are sent.

A regression test feeds these seven numbers into the experiment runner.
It checks a Servers proposal delta of −5 and a final capacity delta of +2.
This checks the report only. Studio and the experiment use different prompts,
and the test provides no new model measurements.

Download the [reconstructed pilot](pilot-over-capacity.json) and choose **Open JSON**
in [Studio](studio.md). The file rebuilds the event stream from the synthetic
limits and seven observed numbers. It contains no raw prompts or engine metadata.
This is a single observed failure, separate from the paired rule-based results.
It does not establish a model error rate or a causal effect of deliberation.

### Agreement and accuracy in the recorded pilot

Both `--compare-reviews` and `--compare-arbiters` report
`recorded_positions` from the verified replies. The gap is the absolute
difference between the two counts. The capacity delta subtracts the
measured target from the smaller count in each pair.

| Recorded pair | Counts | Gap | Capacity delta |
| --- | --- | ---: | ---: |
| Proposals | 12 and 20 | 8 | 0 |
| Revisions | 14 and 17 | 3 | +2 |

Here `gap_change` is −5 and `absolute_error_change` is +2. The teams
moved closer together while their lower estimate moved farther from the
target. The comparison excludes the arbiter's answer. It describes the
observed sequence without attributing the change to peer review.

## Does seeing the peer review change the revision?

Inspect the planned comparison offline.

```sh
python -m brainhouse.experiment --compare-reviews docs/pilot-over-capacity.json
```

The runner verifies the entire recording using the reconstruction described
below. It rebuilds each team's revision request from the current Studio
template. The two variants for that team differ by exactly one line,
the other team's public recommendation. Both retain the original proposal
and the reminder of the team's own measured limit.

| Team | Own proposal | Own limit | Peer recommendation when visible |
| --- | ---: | ---: | ---: |
| Support | 12 | 12 | 16 |
| Servers | 20 | 25 | 14 |

Offline mode reports the four planned inputs as counts and character
lengths. It makes zero requests. The recorded revision minimum and final
answer were both 14. Neither supplies a new response for either variant.

With a configured local provider, run one comparison with **four requests**.

```sh
python -m brainhouse.experiment --local --compare-reviews docs/pilot-over-capacity.json
```

Support goes first without the review and then with it. Servers gets the
opposite order. Add `--reverse-order` to swap the order within both teams
in a separate run. Each request starts from the same recorded history
for that team. A new revision never feeds another request. No new proposal,
critique or arbitration is generated.

- `review_positions` applies the same gap and error calculations to
  fresh replies without the review (before) and with it (after), regardless
  of request order. It is null offline or if any of the four replies failed.
  The separate `--vary-review` experiment has no hidden-review condition
  and omits this field.
- `with_minus_without` gives each team's signed change in invitations.
- `revision_min` takes the smaller of the two replies in each variant.
- `absolute_error_change` subtracts the error without review from the
  error with review, using the distance of each minimum from the target.
  A negative value means the minimum moved closer to the target.

A failed request stays in `attempts` without a retry. Any comparison
requiring that reply is null. Removing the line also changes prompt
length. A single recording cannot separate the value of the advice from
length effects or model variability. This tests revision behavior only.

### Change only the recommended number

Use `--vary-review` to keep the peer's sentence in every request.
Inspect the eight planned inputs offline with this command.

```sh
python -m brainhouse.experiment --compare-reviews docs/pilot-over-capacity.json --vary-review
```

Adding `--local` makes **eight revision requests** in total. Each team
gets two copies of the original recommendation and two copies of a
modified one. Only the last digit changes. Digits 0 through 4 increase
by five and digits 5 through 9 decrease by five. This keeps even 0 and
999 within range. Equal character lengths need not mean equal token counts.

| Recipient | First pair | Second pair |
| --- | --- | --- |
| Support | 11 then 16 | 16 then 11 |
| Servers | 14 then 19 | 19 then 14 |

Here 16 and 14 are the recorded recommendations. The other two are
synthetic interventions. `--reverse-order` swaps the two requests within
each pair. All replies in local mode are fresh, including those marked
`recorded`, which refers to the input.

Within each team in `sensitivity`, `shifted_minus_recorded` gives two signed
differences in replies, always subtracting the original-input result
regardless of call order. Compare them with `repeat_change`, the second
reply minus the first for each identical input. A failure leaves only
differences that require the missing reply null. Offline mode reports
the planned `recommendation_change` but leaves all reply differences null.
A response to a different number can help or hurt. These two repeats
alone cannot establish that the advice improves decisions.

## Compare two decisions on one discussion

From the source checkout, inspect the saved example offline first.

```sh
python -m brainhouse.experiment --compare-arbiters docs/pilot-over-capacity.json
```

The report shows revisions of 14 and 17, measured limits of 12 and 25, the
recorded answer of 14 and zero new requests. A complete Studio model export
of up to 256 KiB also works. The runner reconstructs all eleven events locally
and compares every field before calling a provider. This checks consistency
with the pilot, without establishing who created the file. Partial recordings
and offline rule runs cannot be used for this comparison.

The bundled example predates recording the arbiter handoff, so
`recorded_arbiter_measurements` is `null`. This means unknown. The top-level
`measurements` are reconstructed by the current Studio code. New Studio
model runs also record which two limits went into the final request.
When present, `recorded_arbiter_measurements` reports those values after
checking them against the reconstructed readings. A match establishes
internal consistency only. The file cannot prove receipt by the model or
show whether the model used those numbers.

Read `plan` before sending requests. Each entry identifies the first
revision, the measurement lines to include and the total character count
of both messages. An empty `measurements` object means no measurement
lines are planned. The same digits may occur in the revised positions.
For this example, adding the two measurements and the priority instruction
increases the input from 419 to 497 characters. The report omits the
prompt text. Character counts do not measure tokens or inference cost.

Use `recorded_trace` to follow the seven replies by Studio step number.
For proposals, reviews and revisions, `delta` subtracts the **speaker's**
own measurement, even when the review addresses the other team.
For the arbiter it subtracts the smaller of the two measurements.
A positive delta exceeds the applicable limit. A negative proposal delta
can simply reflect a conservative offer.

In this example, step 5 has a delta of −5. The first positive team delta
occurs at step 6 (+2), so `first_team_excess_step` is 6. This field is
null when neither team exceeds its own limit, even if the arbiter later
does. Compare `proposal_min` (12), `revision_min` (14) and
`recorded_answer` (14) with `expected` (12). The final
`recorded_capacity_delta` is +2. These comparisons describe the recorded
counts. The recorded `stage_path` is `exact`, `over`, `over`. The
`attempts` array contains only new arbitration requests.

The command stops before sending either request if it cannot read the file,
reconstruct the events, verify the saved proposal sources or clean up the
temporary replay database. A cleanup warning means temporary files may
remain on disk. The command omits local paths from these diagnostics.

With an explicitly configured local model, request **two new decisions**.

```sh
python -m brainhouse.experiment --local --compare-arbiters docs/pilot-over-capacity.json
```

The first request uses the two revised positions. The second adds the measured
limits and the instruction to prioritize them. Both use the same reconstructed
Studio discussion. Neither includes the old decision or the scoring target.
The first six model calls are never repeated. Even a recording labeled cloud
cannot select a provider. Only the locally configured loopback endpoint is used.

Each attempt reports the variant, count, elapsed time and signed
`capacity_delta`. A positive delta exceeds the limit. A negative one leaves
capacity unused. A failed attempt has a null delta and an error category.
The other request is still attempted. To check for order effects, repeat with
`--measurements-first` for two more calls in reverse order. Keep the model and
runtime fixed. A single pair cannot establish a general accuracy improvement.

### Does the order of revised positions matter?

The offline regression test reverses the two speakers for each of the eight
cases with memory and again with direct context. The proposals, revisions
and decisions were identical by team in all 16 pairs. The offline arbiter
takes the minimum, which is insensitive to ordering.

Preview the four inputs offline, including their order.

```sh
python -m brainhouse.experiment --compare-arbiters docs/pilot-over-capacity.json --check-order
```

Add `--measurements-first` to preview the reverse sequence. Both offline
commands return zero requests, no attempts and `null` for each entry in
`answers_differ`. Only an explicit `--local` starts the comparison.

For a local model, hold the public discussion fixed and change only the
presentation of the two revisions to the arbiter. The following command
makes **four local requests in total** after verification.

```sh
python -m brainhouse.experiment --local --compare-arbiters docs/pilot-over-capacity.json --check-order
```

| Request | Information | First revision |
| --- | --- | --- |
| 1 | Revisions only | Support |
| 2 | Revisions and measurements | Servers |
| 3 | Revisions only | Servers |
| 4 | Revisions and measurements | Support |

Team labels stay attached to their own counts. The measurement lines
always list Support first. `--measurements-first` exchanges the information
conditions in the table while preserving the order of the first speakers.
The original recording is unchanged.

Requests 1 and 3 form one pair, and 2 and 4 form the other. A server
that simply alternates two answers will give the same answer within
each pair. It can still appear to favor one information condition.
Repeat with `--measurements-first` (four more requests) to reverse the
full sequence. Each prompt then appears once early and once late,
once on an odd request and once on an even request.

Inspect `first_revision` in each attempt and `answers_differ` for each
information condition. A null comparison means at least one request failed.
Equal answers can both be wrong. Compare each `capacity_delta` with zero.
A difference on one pair could also reflect variation between repeated
calls. The experiment does not infer a position preference from one run.

### Compare order changes with repeated inputs

Preview both passes together without contacting a provider.

```sh
python -m brainhouse.experiment --compare-arbiters docs/pilot-over-capacity.json --check-order --repeat-order
```

Add `--local` to make **eight requests in total**. The first four follow
the table above. The next four repeat exactly the same messages in reverse
sequence. Requests 1 and 8 match, as do 2 and 7, 3 and 6, and 4 and 5.
With `--measurements-first` the reversed block comes first. Each prompt
appears once early and once late, on both odd and even calls.

For each information condition, `order_sensitivity` replaces the single
`answers_differ` comparison with signed differences in invitation counts.

- `servers_first_minus_support_first` gives the difference between orders
  in each pass. Subtract the Support-first reply even when it comes later.
- `repeat_change` gives the second reply minus the first for the identical
  input, grouped by the team listed first. A missing reply leaves only the
  differences that need it null. Offline all differences are null.

In a test with alternating replies of 14 and 17, the difference between
orders was zero in both passes. Identical prompts changed by three in
absolute value. A second fixture always selected the first revised count
in the measured condition. Its order differences were +3 and +3, with
zero change on repeats. These are synthetic checks of the calculations.
Two observations per prompt cannot establish a model preference. The
middle prompt repeats immediately, while the others have longer gaps.

## Retrieval results

A separate offline run of the [retrieval probe](storage.md#reproduce-the-retrieval-probe)
used all-MiniLM-L6-v2 at the default cosine threshold of 0.30, with no lexical
fallbacks. The following counts use the same eight synthetic queries.

| Search | First result correct | Correct in top three | MRR at three | Empty on missing answer |
| --- | ---: | ---: | ---: | ---: |
| Lexical | 2/6 | 4/6 | 0.500 | 0/2 |
| Semantic | 5/6 | 6/6 | 0.917 | 2/2 |

Both methods ranked the earlier launch date above its replacement. Similarity
alone does not resolve which fact is current. Check the dates and source records
before treating the highest-ranked result as authoritative.

## Lexical thresholds

Run `python -m brainhouse.retrieval_probe --lexical-sweep`. This command
ignores encoder settings and uses fresh stores for each query and threshold.
Add `--corrections` to run the sweep with the explicit date correction.
The table below uses the original six facts without corrections.

Alongside the two unrelated questions, six new questions ask for absent
details about familiar topics. For example, the flight record states a time
but gives no gate number. [SQuAD 2.0](https://arxiv.org/abs/1806.03822)
inspired this distinction. The questions here are synthetic.

| Minimum cosine (exclusive) | Correct first | Correct in top three | Empty on unrelated | Empty on related but missing |
| ---: | ---: | ---: | ---: | ---: |
| 0.00 | 2/6 | 4/6 | 0/2 | 0/6 |
| 0.10 | 2/6 | 3/6 | 0/2 | 1/6 |
| 0.15 | 1/6 | 2/6 | 2/2 | 1/6 |
| 0.30 | 1/6 | 2/6 | 2/2 | 2/6 |

The flight paraphrase and the question about coffee both ranked the flight
record first with a score of 0.101. Their only shared word with that record
was “the”. A cutoff alone cannot separate them. The JSON lists scores in
the same order as `ranked`. Filtering uses unrounded similarities.
An empty search measures retrieval behavior. It does not establish whether
an answering model would abstain. Test on independent questions before
changing a deployment's default.

## Shared-word control

Run `python -m brainhouse.retrieval_probe --word-overlap` on its own.
Each question gets a fresh in-memory store. Both columns use the same
lexical ranking. The second keeps only records sharing at least one
lowercased word with the question, including common words such as “the”.
Both lists are truncated to three **after** filtering. No model runs.

| Question group | Measure | Default | Shared word required |
| --- | --- | ---: | ---: |
| Original answerable | Target in top three | 4/6 | 3/6 |
| Original missing, both groups | Empty list | 0/8 | 0/8 |
| New direct questions | Target in top three | 6/6 | 6/6 |
| New paraphrases | Target in top three | 1/6 | 1/6 |
| New missing detail on a familiar topic | Empty list | 0/6 | 0/6 |
| New unrelated questions | Empty list | 1/6 | 1/6 |

The new set has six different records and four questions per record.
The filter reduced returned records from 62 to 50 across the 24 questions.
It did not improve the number of correct retrievals or empty lists.
On the original set it lost the library record for the borrowing question.
This small English comparison leaves the default search unchanged. The JSON
includes both rankings for every question so individual changes are visible.

### Can unrelated questions change a later decision?

The `feedback` section of `--word-overlap` runs a separate, deliberately
selected counterexample. Two agents have separate stores with identical
facts about museum admission and spare batteries. They discuss five
questions about coffee, chess, a departure gate, seedlings and the coast,
then receive the same task, “Look up costs”. Only facts compete for the
single proposal slot. Episodes are saved after every council and excluded
from subsequent searches to isolate changes in fact weights.

| Earlier lookups | First agent's battery score for the final task, before → after | Both agents' final source |
| --- | --- | --- |
| Hashes with reinforcement | 0.124 → 0.155 | Batteries |
| Hashes with reinforcement disabled | 0.124 → 0.124 | Museum |
| Word frequencies with reinforcement | No hit → no hit | Museum |

The museum score stayed at 0.149 in both hashed runs. Each earlier question
retrieved the battery record despite sharing no words with it. Five boosts
of 0.1 raised its energy from 1 to 1.5. The score multiplier rose from 1 to
1.25. With word frequencies all five earlier lookups returned nothing.
The initial and final measurements and the last council never reinforce.

Each responder quotes its first record or reports no record, asks its peer
to check the quote and retains its proposal. The arbiter accepts matching
quotes and otherwise reports disagreement. The report reads each agent's
sources back from its saved episode. Both agents can agree on an irrelevant
record even when source freshness checks pass. This fixture demonstrates
a failure mechanism. It cannot estimate its frequency or how a language
model would handle the same evidence. Use `RecallPolicy(reinforce=False)`
for exploratory councils when a lookup alone should carry no extra weight.

Two further runs simulate an encoder exception on every batch.
Compare `simulated_outage` and `simulated_outage_guarded`. The five earlier
decisions and saved sources match, and both agents report `lexical-fallback`
throughout. Each step reads `reinforced` from both saved episodes.
It is true for both agents during the five default lookups and false
for both during the protected lookups. The final measurement leaves it
false in both runs. With the default settings, the battery record again displaces
the museum record. With `RecallPolicy(reinforce_fallback=False)` its score
stays at 0.124 and both final proposals cite the museum. This comparison
uses the real fallback search and a deliberately failing encoder. It
measures no model accuracy.

## Control for explicit corrections

Run `python -m brainhouse.retrieval_probe --corrections` to compare the original
corpus with a version in which the update explicitly replaces the earlier date.
Both variants insert the same six texts. The correction supplies additional
information about which record is current. It removes the old record from
the ranking pool for every query, regardless of the expected answer.

With lexical recall, the revised date moved from second to first. The library
query also improved because the old date had been an unrelated false match.
Top-one accuracy changed from 2/6 to 4/6. The number of correct results in the
first three stayed at 4/6, and both missing-answer queries still returned hits.
This is a test of an explicit revision link, not automatic detection of updates.
