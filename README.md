![Two studies and a shared meeting room overlooking the mountains at dusk](docs/house.png)

<h1 align="center">BrainHouse</h1>
<p align="center">Give each agent its own SQLite memory. Bring them together for a decision.</p>
<p align="center"><samp>0.2.0 &nbsp; / &nbsp; Python 3.11+ &nbsp; / &nbsp; standard library &nbsp; / &nbsp; MIT</samp></p>

<p align="center"><strong>English</strong> · <a href="README.es.md">Español</a> · <a href="README.zh-CN.md">简体中文</a></p>

## What is BrainHouse for?

BrainHouse is a Python library for testing how agents use separate memories to make a shared decision. Studio lets you follow one small experiment from a retrieved fact to a final answer. Use the Python API for your own tasks, responders and persistent stores.

**How many people can join a pilot?** Support can onboard 12 people. Servers can handle 25. A good decision respects both limits. Change one fact, run the council again and check which source explains the new answer.

[Watch the 36-second demo](docs/studio.mp4) · [Studio guide](docs/studio.md)

[Quick start](#quick-start) · [Connect a local model with Basalt](#connect-a-local-model-with-basalt) · [Optional cloud provider](#optional-cloud-provider) · [Local semantic search](#local-semantic-search) · [Keep memory local](#keep-memory-local) · [Troubleshooting](#troubleshooting)

## Quick start

Install Python 3.11 or later. Open a terminal in the folder containing `pyproject.toml` after cloning or unpacking the source. The offline demo uses the standard library and requires no API key or package installation. If your system uses `python3` or `py`, substitute that command for `python` throughout.

```sh
python --version
python -m brainhouse.studio
```

Open [BrainHouse Studio](http://127.0.0.1:8765) and select **Run council**. Follow the proposals, reviews and revisions beside the live memory graph. Switch agents, inspect a source and select the decision node to revisit recalled records. Change Support from 12 to 40 and run again. The decision moves from 12 to 25.

The default pilot uses local rules and disposable SQLite stores. Save a timeline with **Export JSON** and reopen it with **Open JSON**. Replay makes no model calls. [Server-side model settings](docs/studio.md#optional-model-mode) support compatible local endpoints such as Basalt and explicitly enabled cloud providers.

Select **Play example** to see a recorded local model recommend 14 invitations when only 12 were possible. No model or separate file is required.

**Stop** interrupts the current run. The provider may finish an outstanding request. Press **Ctrl+C** in the terminal to shut down Studio.

## Install the library

To import BrainHouse in another project, create an environment and activate it in your terminal. Choose the commands for your system.

**Windows · PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux · Bash**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

From the source directory run `python -m pip install .`. Building from source may download build tools. For offline installation, run the following command instead from the directory containing the downloaded wheel.

```sh
python -m pip install --no-index ./meriloop_brainhouse-0.2.0-py3-none-any.whl
```

## Connect a local model with Basalt

Start Basalt separately and load a model. The server must accept OpenAI-compatible chat requests at `/v1/chat/completions` over HTTP on `127.0.0.1`, without authentication. Note the **server port** and **exact model ID**. Leave the server running. In a second terminal, activate the environment and choose one block below.

**PowerShell 7**

```powershell
pwsh -NoProfile -Command {
    $port = Read-Host "Local model server port"
    $env:BRAINHOUSE_ORIGIN = "http://127.0.0.1:$port"
    $env:BRAINHOUSE_MODEL = Read-Host "Local model ID"
    python -m brainhouse.studio --mode local --port 0
}
```

**Bash**

```bash
(
    read -r -p "Local model server port: " port
    read -r -p "Local model ID: " model
    BRAINHOUSE_ORIGIN="http://127.0.0.1:$port" BRAINHOUSE_MODEL="$model" \
        python -m brainhouse.studio --mode local --port 0
)
```

Enter just the port number at the first prompt. Studio chooses a separate free port for the browser. Open the address printed by **BrainHouse Studio (local)** and select **Run council**. A complete run sends seven requests to the same model. Each reply must contain one JSON object such as `{"count":12}`, with an integer from 0 to 999. Studio supplies the surrounding sentences. Replay makes no requests to the model.

## Optional cloud provider

Configure the Studio process with an HTTPS origin in `BRAINHOUSE_ORIGIN` (no path or query) and an ID in `BRAINHOUSE_MODEL`. If required, inject `BRAINHOUSE_API_KEY` through a secret manager. Keep keys out of files, shell commands, URLs and the browser. Only then run `python -m brainhouse.studio --mode cloud --port 0`. Each confirmed run sends synthetic inputs and public counts to the provider and may incur charges. [Connection details](docs/studio.md#optional-model-mode).

## Local semantic search

The chat model generates replies. A separate encoder helps agents find related wording. Studio keeps lexical search for reproducible replays. To try embeddings with the Python API or retrieval probe, install the optional dependencies from the source directory. Use a trusted local Sentence Transformers folder containing `modules.json` and safetensors weights.

```sh
python -m pip install ".[semantic]"
```

**PowerShell**

```powershell
$env:BRAINHOUSE_ENCODER_DIR = Read-Host "Local encoder directory"
```

**Bash**

```bash
read -r -p "Local encoder directory: " BRAINHOUSE_ENCODER_DIR
export BRAINHOUSE_ENCODER_DIR
```

Set `BRAINHOUSE_ENCODER_DIR` to that folder in the current terminal. Run `python -m brainhouse.retrieval_probe` and compare `baseline` with `candidate`. Check for fallbacks before interpreting the scores. The encoder loads on the CPU using local files. [Python setup and fallback behavior](docs/storage.md#optional-semantic-search).

## Try it offline

Alice knows when Kestrel ships. Bob knows when Merlin ships. Can either agent retrieve the other’s release date?

From the repository root, run the demo with Python 3.11 or later. It uses temporary databases and needs no API key.

```sh
python -m brainhouse
```

```text
After reopening both databases
Query      Alice   Bob
Kestrel    hit     -
Merlin     -       hit

Council / scripted responses
alice: Limit Tuesday to a pilot.
bob: Keep the full release on Friday.
decision: Pilot Tuesday. Full release Friday.
```

The first half writes real SQLite files, closes them, then runs both queries against each reopened database. The second half uses scripted responses so you can inspect the handoffs without a model. [Read the demo](brainhouse/__main__.py).

## Keep memory local

Install from a local checkout with `python -m pip install .` to use BrainHouse in another project. Each agent ID selects a directory under the house root. Reuse the same root and ID to resume a session.

The example below stores data in `data/apartments/alice/brain.db`. Keep that directory out of Git. Use `reinforce=False` to inspect memories without increasing their weight.

```python
from brainhouse import Agent, House

house = House("data")
with Agent(house.apartment("alice")) as alice:
    alice.learn("Kestrel launches on Tuesday.")

with Agent(house.apartment("alice")) as alice:
    print(alice.recall("Kestrel", reinforce=False)[0]["text"])
    # Kestrel launches on Tuesday.
```

## Share a decision

For your own task, replace the two `Reviewer()` instances below with your own `respond(stage, prompt)` functions and pass a separate `arbitrate(stage, prompt)` function to `run_council`. Both callbacks return text. Use a separate client or session per agent if your model retains conversation history.

| Stage | What gets shared |
| --- | --- |
| Propose | Each agent receives the task, its own matching memories and its own skill results. |
| Critique | Each agent reviews every other proposal. |
| Revise | Each author gets its own proposal and the feedback it received. |
| Synthesize | The arbiter receives the task and revised positions. Each agent saves an episode in its own database. |

A three-agent council makes **13 calls** to response functions. [See the callback contract and example](docs/council.md).

## Change a memory, change the decision

How many users can join a pilot? Support and infrastructure each store a capacity limit. Each reviewer reads its own measurement, proposes a number, then revises it after seeing the other team's constraint.

```sh
python -m brainhouse.pilot
```

```text
Support 12 / Servers 25 -> Invite 12 users.
Support 40 / Servers 25 -> Invite 25 users.
```

The [example](brainhouse/pilot.py) uses plain Python rules. Change either input to see which constraint sets the final limit. No model calls are involved.

### Can you still use yesterday’s decision?

Support lowers its limit from 12 to 3 after the vote. Reopen both stores
and check the saved copies by round ID. This example runs offline and
removes its temporary files when it finishes.

```python
from tempfile import TemporaryDirectory
from uuid import uuid4
from brainhouse import Agent, House, inspect_round, run_council
from brainhouse.pilot import Reviewer, decide

with TemporaryDirectory() as root:
    house = House(root)
    key = uuid4()
    with (
        Agent(house.apartment("support"), respond=Reviewer()) as support,
        Agent(house.apartment("servers"), respond=Reviewer()) as servers,
    ):
        limit = support.learn("Pilot capacity: 12")
        servers.learn("Pilot capacity: 25")
        vote = run_council(
            "Pilot capacity", [support, servers], arbitrate=decide,
            round_id=key, require_current_sources=True,
        )
        print(vote["synthesis"])  # Invite 12 users.
        support.correct_fact(limit, "Pilot capacity: 3")

    with Agent(house.apartment("support")) as a, Agent(house.apartment("servers")) as b:
        report = inspect_round(key, [a, b], include_retrieval=True)
        assert report["same_synthesis"]
        for name, copy in report["participants"].items():
            assert copy["source_count"] == 1
            assert copy["proposal_backend"] == "lexical"
            assert copy["proposal_reinforced"] is True
            print(name, copy["status"])
```

Both agents saved the same decision. Support reports `outdated` because
its measurement changed. Servers reports `current` because its own sources
still stand. Run a new council before acting on the old invitation count.

During a round, [source checks](docs/council.md#changes-during-a-discussion)
can raise `StaleProposal` if a reported record changes. Writes commit
separately. [Check each copy](docs/council.md#check-the-copies-before-reusing-a-decision)
before retrying.

## Measure the effect

Run the remaining commands from a source checkout to access the bundled recording and guides.

```sh
python -m brainhouse.experiment
python -m brainhouse.experiment --studio-depth
python -m brainhouse.experiment --changing-limits
python -m brainhouse.experiment --round-lookup
python -m brainhouse.retrieval_probe
python -m brainhouse.retrieval_probe --history
python -m brainhouse.retrieval_probe --history --words
```

From the source directory, trace how the example went from 12 to 14 and preview the [peer review comparison](docs/experiment.md#change-only-the-recommended-number). Both commands run offline. The second prepares eight requests and sends none.

```sh
python -m brainhouse.experiment --compare-arbiters docs/pilot-over-capacity.json
python -m brainhouse.experiment --compare-reviews docs/pilot-over-capacity.json --vary-review
```

Use [`--round-lookup`](docs/experiment.md#asking-about-a-specific-past-round) to check whether a result came from the requested round. The [Python example](docs/council.md#read-a-decision-for-a-known-round) shows how to keep the original decision available after correcting a fact.

To inspect past decisions, use `agent.recall(query, kinds=("episode",), reinforce=False)`. Omit `kinds` when you also need current facts. Compare both [history searches](docs/storage.md#retrieving-both-sources) above. `--words` uses word frequencies and ignores word order.

Compare `accuracy` with `joint_accuracy`. The second metric counts correct answers only when both current limits reached the planner or the respective council members. The [Studio depth test](docs/experiment.md#studio-retrieval-depth) checks how many search results each agent needs.

In the [paired rule-based experiment](docs/experiment.md), all four conditions solved eight of eight cases. The council used seven times as many response calls as one planner. The [retrieval probe](docs/storage.md#reproduce-the-retrieval-probe) also shows where lexical search fails. Install the optional `semantic` extra and provide a local encoder to test semantic retrieval.

## Troubleshooting

- **No module named brainhouse** — run from the folder containing `pyproject.toml` or install the wheel with the same Python interpreter.
- **Port in use** — run `python -m brainhouse.studio --port 0` and use the printed address.
- **Model error** — check that the server is running, the ID matches, the origin omits `/v1` and the reply follows the JSON format. Restart Studio after changing settings.

## Where it fits

BrainHouse is an experimental library for small, trusted Python applications. Recall uses hashed words and adjacent word pairs. It scans the local database on each query and can miss paraphrases or return unrelated matches.

**Storage compatibility.** Version 0.2.0 reads 0.1.0 databases directly. Use a new directory for stores from earlier prototypes with different vector formats.

Separate files keep routine searches scoped to one agent. Code with filesystem access can still read other files. A model callback can also pass information into a shared proposal. Use synthetic data when experimenting.

[Storage and behavior](docs/storage.md) · [Development guide](CONTRIBUTING.md) · [MIT license](LICENSE)
