# Council studio

[Watch the 36-second offline demo](https://cdn.jsdelivr.net/gh/meriloop/BrainHouse@v0.2.0/docs/studio.mp4). Two runs show how changing the support limit from 12 to 40 moves the decision to the server ceiling of 25. The recording uses synthetic data and the built-in rules.

| Time | What to look for |
| --- | --- |
| 00:02–00:06 | The agents recall records and independently propose 12 and 25 invitations. |
| 00:11 | Selecting the saved decision reveals dotted lines to the records Servers recalled. |
| 00:14 | **Support 12** opens the original staffing plan in the other agent's memory. |
| 00:15–00:17 | Hovering over **#2 · 0.507** highlights a tentative similarity link. Selecting it opens the onboarding budget. |
| 00:19 | The second run starts with Support at 40. The server limit stays at 25. |
| 00:32 | **Servers 25** opens the load test that sets the new ceiling. |

Run `python -m brainhouse.studio` and open [the loopback studio](http://127.0.0.1:8765).
Close the server with Ctrl+C. All assets ship with the package. The server binds only
to the IPv4 loopback address and accepts one pilot at a time.

If the default port is busy, run `python -m brainhouse.studio --port 0` and
open the address printed by that process. The operating system selects a
free port. To choose a specific port, replace `0` with its number.

## Play the recorded example

Select **Play example** to watch a local model exceed a measured limit.
Studio sends the two synthetic limits and seven recorded counts to its
loopback replay handler. It rebuilds the same eleven events as the
[sample export](pilot-over-capacity.json). This works from the wheel
without a separate JSON file. No model runs, even on a cloud-configured
server. The interface labels the timeline **Example · Recorded local model**.

The example replaces the current timeline once loaded. Export any run
you want to keep first. The form retains your next run's limits. Pause
to inspect the replies or use **Restore limits** to copy the example's
values into the form after playback. Exporting the example includes the
entire recording even if playback is paused.

## Follow a decision

1. Set Support to 12 and Servers to 25, then select **Run council**.
2. Switch between agents. Each has its own temporary SQLite store. A record ID is
   meaningful only within that agent. Select a circle to see its source and energy.
   Dashed edges mark tentative similarity. Gold marks the latest recall for that agent.
3. Select a numbered button in a **Recall** entry to open that agent's record.
   Under the council's decision, **Measured limits** links to the two original
   capacity records, even if a model proposed a different number. Editing the
   next run's inputs leaves these links unchanged.
4. In the **Saved** entry, select **Support copy** or **Servers copy**.
   This opens that agent's **Decision** node, with the shared decision,
   the review received from the other agent and the agent's own revision.
   Select **Compare Servers copy** or **Compare Support copy** to switch
   directly between them. The numbered buttons open records recalled
   before the proposal. From a recalled fact, **View Support decision**
   or **View Servers decision** returns to the corresponding copy.
   These links appear only after a confirmed save. Retrieval alone cannot
   establish influence. The offline rules use the numeric capacity record.
5. Raise Support to 40 and run again. The binding constraint moves to Servers.
   Each run starts from a fresh pair of stores. The delay between events is for reading,
   so the timeline does not measure inference latency.

When a proposal differs from its team's own measurement, a step button
under the votes shows the difference. A lower proposal leaves room within
that limit. The first reply above its author's limit is marked in gold and labeled
**First excess**. If both proposals exceed their own limits, both
measurement links remain available. Only the earlier reply gets this
label. A final decision above capacity has a separate warning, even if
every agent stayed within its own limit.
Select a button to highlight the reply and open the measurement in the
graph. This leaves the replay position and exported events unchanged.

In the [recorded pilot](pilot-over-capacity.json), Servers proposed 20
against a measured 25 at step 5. At step 6 Support recommended 14 against
its own limit of 12. Once both revisions arrive at step 9, **Gap 8 → 3**
shows how far apart the teams were before and after review. **Lower count
12 → 14** compares the smaller proposal with the smaller revision. Both
revisions now exceed the measured limit of 12. The final decision also
exceeded capacity by two.

The comparison appears when the lower count changes or the lower revision
differs from capacity. Gold means even the lower revision is too high.
The comparison stays visible if the arbiter later corrects the number.
Rewind before the second revision to hide it. The final decision has its
own capacity check. These labels use the same counts as the
[offline comparison](experiment.md#agreement-and-accuracy-in-the-recorded-pilot).

In the Servers decision node, **Review from Support** shows 14 and
**Servers revision** shows 17. In the Support copy, the review from
Servers shows 16 and the revision shows 14. Both copies record the same
final count of 14. The differences shown above the timeline are calculated
from the replies and limits. They cannot
establish what caused the final decision.

For a fact, **Similarity** lists its neighbors from highest to lowest cosine
similarity. A dashed button matches a tentative edge. Hover over a button or
focus it with the keyboard to highlight that edge and its destination. Activate
the button to inspect the other record without changing agents. For example,
select **#3 Verified** in Support, then **#2 · 0.882** to see the budget.
The similarity compares two stored texts. The **Score** above it measures
the selected record against the task during recall and includes its energy
before reinforcement.

For example, open the recorded pilot and select the Support capacity node.
**Energy 0.95 → 1.05** compares the initial and displayed snapshots.
**Recalled 1 of 5** is the position in Support's retrieval results.
Record #6 stayed at 0.95 and shows **Not recalled**. Move the slider to
step 2 and switch to Servers. Its recall happens at step 4, so only the
initial energy is visible until then. The decision node is created after
the search and has no recall rank.

With the agent selector focused, press **Tab** to visit the graph nodes.
Press **Space** or **Enter** to inspect a node. **Recalled** beside the
score identifies a retrieved record even without the gold outline. Select
the decision node and press **Tab** again to visit its source buttons.

## Export and reopen

The **Server** label identifies the mode used for a new run. Read the line
above the votes to identify the displayed timeline. **This session** marks
a run started here. **JSON** marks an imported recording. For a model file,
the local or cloud label comes from the file and its origin is unverified.
Opening a recording never changes the server mode.

In model timelines the bold number in each proposal, review, revision
and decision is the accepted count. Studio supplies the surrounding
sentence. The label above the votes distinguishes counts received during
this session from counts reconstructed from a recording. For example,
the recorded Support review uses 14. Its phrasing is a template. The JSON
contains the formatted reply and excludes raw provider output. Successful
reconstruction checks consistency and cannot authenticate the provider.

The limits beside that label belong to the displayed run. Editing inputs,
pausing playback or failing to open a file leaves them intact. When the inputs
differ, a note under the form shows which limits the graph and JSON export use.
**Restore limits** copies those values back into the form without starting a
run or contacting a provider. Opening a valid file loads its limits.

**Partial** means the captured sequence ends before the save event. Moving the slider
back on a complete recording does not make it partial.

Studio checks the recalled sources before publishing each reply. If a
source was withdrawn while the agent was responding, **Source mismatch**
ends the stream before that reply. Export retains only the events already
received. The interrupted request may still have consumed a model call.

Before sending each memory snapshot, Studio compares both teams’ fact IDs,
types, texts and source labels with the six synthetic records expected per
team. An extra reading or an altered note stops the stream with **Source
mismatch** before the affected snapshot reaches the browser. If the first
snapshot fails, no new timeline starts. Export still refers to the previous
timeline if one was open. Otherwise it stays disabled.

Before confirming a save, Studio reads both episodes back from SQLite and
compares the record IDs, order and scores with each agent's original recall.
It also checks each saved task, received review, revision and shared
decision against the discussion before sending the final graph. If a
record differs, has been retired or has invalid source references, Studio reports
**Source mismatch** and withholds the save event. Export keeps the public
events through the decision. The warning itself stays out of the recording.

If the decision arrived but the save event did not, Studio shows **Save
unconfirmed**. The number remains visible and exportable. The timeline cannot
establish which agents finished writing, so the graph shows no decision node.
This distinction survives reopening the file. Even a complete run uses
temporary databases. Export the JSON to keep a copy after the session ends.

If Studio reports a **Storage error**, export the events already received
before starting another run. If the temporary folder or database could not
be created, no new timeline exists. **Export JSON** still refers to the
previous timeline, if any. Check the displayed limits before exporting.
Studio omits local paths and database error text from the file.

**Cleanup warning** means both saved episodes were verified, but the
operating system reported an error removing the temporary house. Synthetic
databases may remain on disk. Export still includes the full timeline.
The warning stays out of the JSON. If cleanup fails while opening a file,
Studio keeps the previous timeline and reports an import failure. You can
retry without restarting Studio. If a model, storage or source check fails first,
the live view keeps that error and adds **Temporary files may remain** when
cleanup also fails. Neither error becomes a timeline event. After a disconnect,
the server can no longer deliver a cleanup warning to that browser.

**Stop** disconnects the live stream. **Replay** starts the captured sequence
from the beginning. The button beside the slider changes to **Pause** during
playback. Press **Space** on it to pause and again to resume without scrolling
back to the form. During a live run, keyboard focus moves from **Run council**
to **Stop**. If you move to a graph node, it keeps focus as new events arrive.
Use the slider to view the graph at an earlier event, then select **Resume**
to continue from there. Move the slider to the last event to replay from the
beginning. Scrolling up in the discussion keeps your place while events
arrive. Scroll back to the bottom to follow new entries.

**Export JSON** saves the entire captured sequence, including events after
the slider position. Stopped runs may contain only a prefix.

**Open JSON** accepts schema 1 pilot exports up to and including 256 KiB.
Studio and the command-line comparison read UTF-8 with or without a byte
order mark. If an editor saved the file as UTF-16 or UTF-32, save a copy
as UTF-8 before opening it. The command-line comparison checks the public
fields and number limits before creating a temporary replay database.
The browser runs the same field checks before contacting the server.
Both reject duplicate, missing, extra or mistyped fields, including
fields inside graph nodes and the saved episode text. For example, an
edge's shadow flag must be a boolean and its endpoints must be integers.
A failed import leaves the previous timeline available for playback and export.

For an offline run the browser sends the two limits and event count to the
loopback reference endpoint. For a model run it also
sends the mode label, up to seven recorded numbers and a `handoff` flag
when the file includes the final request measurements. No prompt, file path,
provider configuration or arbitrary reply text is sent. Opening an export never
calls a model.

For schema 1, public counts appear at events 3, 5, 6, 7, 8, 9 and 10.
When a model replay specifies a length, the server requires exactly the
counts through that event. Both a ten-event decision and an eleven-event
saved timeline use seven counts. Older clients can omit the length to
reconstruct through the first missing reply.

New model runs include an optional `arbiter_measurements` object at event
10 with the Support and Servers limits supplied to the arbiter. The browser
and command-line reader check both integers against the task and regenerated
session. Studio labels the decision accordingly. Older schema 1 recordings
remain readable and show “Arbiter inputs not recorded.” Re-exporting one
preserves that uncertainty. Older readers with strict field checks may
reject the added field. Use the updated reader for new exports.

Reconstruction stops at the last recorded event. A recording ending at the
decision can reopen without repeating the final episode writes. Reconstruction
still needs working temporary storage to seed the agents and replay searches.

The browser compares every parsed event with a local reconstruction, including
the agent, order, graph, scores and public messages. A matching prefix is marked
partial. On mismatch the current timeline stays intact.

Studio and the command-line recording comparison check the decimal values
in the file before accepting numeric matches. Schema 1 uses at most four
decimal places. Equivalent spellings such as `1` and `100e-2` match.
A changed source ID such as `1.0000000000000001` fails even if a floating-point
parser would round it to `1`. The command-line comparison requires all 11
events from a model run. Studio also accepts partial and offline recordings.

- **Verified** means the offline rules reproduced the events from the limits.
- **Reconstructed** means the events were consistent with the recorded numeric
  replies. The model was not rerun. Someone could create a different consistent
  recording, so neither status authenticates the sender or validates the decision.

## Browser regression check

Install the development extras and Playwright, then select an installed browser.
Set `BRAINHOUSE_BROWSER=chrome` for Google Chrome or `BRAINHOUSE_BROWSER=chromium`
for Playwright Chromium. Run `python -m pytest tests/test_browser.py`.
The check uses an ephemeral port, a fresh headless browser context and synthetic limits.

## Optional model mode

The default command ignores provider settings. To experiment with a compatible local
server such as Basalt, start the model separately, then set these environment variables
for the studio process only.

| Variable | Value |
| --- | --- |
| `BRAINHOUSE_ORIGIN` | Local HTTP origin on numeric IPv4 loopback with the provider port, without a path |
| `BRAINHOUSE_MODEL` | Model ID reported by that server |
| `BRAINHOUSE_API_KEY` | Optional cloud bearer credential, ignored in local and offline modes |

Local requests never include an Authorization header. The Python adapter
rejects a nonempty `credential` in local mode, including when copying a
cloud configuration with `dataclasses.replace`. Create a fresh local
configuration with `PilotModel.configured("local")` after setting the
local origin and model ID.

### Try a local server for one session

Activate the Python environment where you installed BrainHouse. Start Basalt
or another compatible server separately. Enter its **port number** and the
**model ID** it reports when prompted. Leave out the URL, API path and any
credentials. Each example runs in a child shell so your original settings
are unchanged when you exit.

PowerShell 7

```powershell
pwsh -NoProfile -Command {
    $port = Read-Host "Local model server port"
    $env:BRAINHOUSE_ORIGIN = "http://127.0.0.1:$port"
    $env:BRAINHOUSE_MODEL = Read-Host "Local model ID"
    python -m brainhouse.studio --mode local --port 0
}
```

Bash

```bash
(
    read -r -p "Local model server port: " port
    read -r -p "Local model ID: " model
    BRAINHOUSE_ORIGIN="http://127.0.0.1:$port" BRAINHOUSE_MODEL="$model" \
        python -m brainhouse.studio --mode local --port 0
)
```

Open the address printed by **BrainHouse Studio (local)**. The `--port 0`
option picks a free port for the browser interface. The model server keeps
its own port. Opening the page does not test the provider. **Run council**
starts inference. Press Ctrl+C in the terminal to end this Studio session.
To return to offline rules, run `python -m brainhouse.studio`.

If setup fails, use the setting named in the terminal message.

| Message mentions | Check |
| --- | --- |
| `BRAINHOUSE_ORIGIN` | Supply the model server's HTTP origin on `127.0.0.1`. Use its listening port from 1 to 65535. Omit `/v1` and any endpoint path. |
| `BRAINHOUSE_MODEL` | Copy the exact ID reported by the model server. Use 1 to 256 printable characters without surrounding whitespace or line breaks. |
| A different port from the model server | Keep the provider settings unchanged. Start Studio with `--port 0` to choose another port for the interface. |

### What reaches the model

With the variables already set, run `python -m brainhouse.studio --mode local`.
The studio sends seven non-streaming
POST requests to the provider's `/v1/chat/completions` route for a completed pilot.
Each proposal uses only that agent's retrieved facts. Reviews receive the peer's
proposal and the reviewer's earlier count. Revisions receive reviews. During
both stages the team also receives its own numeric limit from the original
proposal input. A proposal can differ from that measurement. The final
request receives both revised positions and the numeric capacity each agent
actually saw at proposal time. The arbiter receives no additional memory text.

**Missing or ambiguous limit** means the agent did not see exactly one
measurement line in the proposal input. Studio stops before requesting that
proposal. Earlier requests may already have run. Export contains only the
received events. A recording from a modified or faulty retrieval path can
fail verification if the current Studio cannot reproduce its recall.

The same provider
serves all roles and may retain requests. Separate stores do not provide
provider-side isolation.

Each request must return exactly one entry in `choices`. Multiple entries
are rejected even when their counts agree. If the message includes a
`role`, it must be `assistant`. A missing role is accepted for compatibility
with local providers. A nonempty refusal or tool request invalidates the
reply even if its content includes a number. BrainHouse never runs tools
requested by the provider. The omission experiment also treats a refusal
accompanying a null count as a provider error, so it cannot earn credit
for abstaining.

A non-null `error` in the response, choice or message invalidates the
entire reply, even with HTTP 200 and a plausible count. If present,
`finish_reason` must be `stop`. The adapter accepts only standard JSON
whitespace around the count field.

Each reply must contain a single JSON object such as `{"count":17}` in the assistant's
content field. Only integers from 0 through 999 are accepted. The studio renders the
numbers using fixed phrases. It preserves suboptimal answers and stops on malformed
output without substituting a rule-based decision. The response limit is 64 KiB.
When a provider declares a response length, Studio checks that it received
all the bytes before accepting a decision. A premature disconnect counts as
an unavailable provider even if the partial response parses as JSON. A
missing length is supported for chunked and connection-delimited replies.
The socket timeout is 30 seconds per blocking operation. **Stop** disconnects
the browser. A connection attempt already in progress may take time to finish.
Studio checks for a disconnect both before connecting and again before sending
the prompt. It also interrupts a pending response read. A provider may continue
work on a request already received. A busy server leaves the previous timeline
available for export. Studio allows one live run and one independent recording
check at a time. You can reopen a file while a stopped run finishes closing.
Recorded counts can be replayed and reopened offline.

If **Model error** appears, check the stage and message below the timeline.
A rejected request can indicate a configuration problem. An unavailable model
can indicate a connection failure or a server error. An invalid count means
the response failed validation. Duplicate field names in a provider reply
also trigger this error, even outside the count itself. Studio displays a fixed description and omits
the raw reply. **Export JSON** keeps the events before the failure. On reopening
the file, **Partial** indicates where the discussion ended. Replaying it makes
no requests to the provider. Starting a new run repeats the entire pilot.

Cloud mode requires a deliberately configured HTTPS origin and the separate
`--mode cloud` option. It sends the synthetic inputs and public numeric handoffs to
that provider and may incur charges. The browser shows both proposed limits
and asks before each new cloud run. Cancelling keeps the displayed timeline.
The internal `/run/cloud` route requires the browser's explicit
`X-BrainHouse-Cloud: confirmed` header to guard against accidental submissions.
This flag does not authenticate callers or prove a person approved the request.
Use only on a trusted local machine. Other local processes can contact the studio.
Keep credentials out of command lines, source files, URLs and browser inputs.
The browser cannot select the provider endpoint or model. The server does not
follow redirects. Opening an offline export never calls the model.
