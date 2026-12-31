![Two studies and a shared meeting room overlooking the mountains at dusk](docs/house.png)

<h1 align="center">BrainHouse</h1>
<p align="center">A Python research prototype for AI agents with separate SQLite memories and a shared decision process.</p>
<p align="center">
  <a href="https://github.com/meriloop/BrainHouse/actions/workflows/check.yml"><img src="https://github.com/meriloop/BrainHouse/actions/workflows/check.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://github.com/meriloop/BrainHouse/releases/latest"><img src="https://img.shields.io/github/v/release/meriloop/BrainHouse?color=e7a450" alt="GitHub release"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.11%2B-16665b" alt="Python 3.11+"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/core-standard%20library-525574" alt="Standard library"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-253a3b" alt="MIT license"></a>
</p>

<p align="center"><strong>English</strong> · <a href="README.es.md">Español</a> · <a href="README.zh-CN.md">简体中文</a></p>

**BrainHouse helps you find where a team of AI agents went wrong.** Each agent has its own SQLite memory. You can check which facts it retrieved, compare its first answer with its revision and trace the final decision back to the discussion.

![Studio recalls agent memories and resolves two estimates to 12 invitations](docs/studio.gif)

[Watch the 36-second demo](https://cdn.jsdelivr.net/gh/meriloop/BrainHouse@v0.2.0/docs/studio.mp4) · [Full guide](docs/guide.md) · [Studio](docs/studio.md) · [Local models](docs/studio.md#try-a-local-server-for-one-session) · [MCP](docs/mcp.md)

## What am I looking at?

Support can onboard **12** people. The servers can handle **25**. Both limits apply, so the largest safe invitation list is **12**. The animation above shows the offline rules getting it right. Here is the same problem in a recorded local model run.

![Support recalled a capacity of 12 but revised its answer to 14. The final decision exceeded capacity by two.](docs/recorded-decision.png)

| Where to look | What happened |
| --- | --- |
| **Memory** on the left | Each circle is one record for the selected agent. Select **#1 Capacity** to see the staffing plan and its limit of **12**. Gold outlines mark retrieved records. Lines show text similarity, with dashes for weaker matches. |
| **Council** on the right | Support started at **12**. At **Step 6**, while reviewing the other proposal, it first exceeded its own limit. Its revised answer was **14**. Servers went from **20** to **17**. |
| **Decision** | The arbiter chose **14**. The agents moved closer together, yet two people would have gone without support. No invitations were sent. |

The graph shows what was retrieved. It cannot tell us why the model changed its answer. Here we can rule out a missing record and inspect the review step. In this earlier run the arbiter received only the revisions. [The current prompt also includes the measured limits.](docs/experiment.md)

## Try it offline

From the repository root, run the following command with Python 3.11 or later. The offline demo uses the standard library. No API key or model download is needed.

```sh
python -m brainhouse.studio
```

Open [Studio](http://127.0.0.1:8765) and click **Run council**. Select a node in the memory graph to see its source. Change the Support limit and run again.

| Support limit | Server limit | Rule-based decision |
| ---: | ---: | ---: |
| 12 | 25 | 12 invitations |
| 40 | 25 | 25 invitations |

Select **Play example**, then **First excess** to inspect Step 6. Select **Support 12** under **Measured limits** to compare the reply with its source. **Export JSON** saves the timeline. **Open JSON** replays it without a model call.

Studio uses temporary databases and a fixed scenario. For your own tasks, use the Python API with a persistent directory and your own response functions.

## Connect an MCP client

Install from `main` with Python 3.11+. The 0.2.0 wheel predates MCP. On Windows, replace `.venv/bin/python` with `.venv/Scripts/python.exe`.

```sh
git clone https://github.com/meriloop/BrainHouse.git
cd BrainHouse
python -m venv .venv
.venv/bin/python -m pip install ".[mcp]"
```

In a client that supports local **stdio** servers, merge this entry into its MCP settings. Replace both example paths with absolute paths. Use a private data directory outside the checkout.

```json
{
  "mcpServers": {
    "brainhouse": {
      "command": "/example/BrainHouse/.venv/bin/python",
      "args": ["-m", "brainhouse.mcp_server", "--root", "/example/brainhouse-data", "--agent", "planner"]
    }
  }
}
```

Restart the client and ask it to run `run_pilot` with `support=12` and `servers=25`. Expect **Invite 12 users.** This offline demo uses temporary memory. For persistent facts, `recall` searches the selected agent. Append `--allow-write` to `args` to enable `remember`. [Tool examples and privacy](docs/mcp.md)

## Use the Python library

Install from the checkout with `python -m pip install .`.

```python
from brainhouse import Agent, House

house = House("data")
with Agent(house.apartment("support")) as agent:
    agent.learn("Pilot capacity: 12")

with Agent(house.apartment("support")) as agent:
    hits = agent.recall("Pilot capacity", reinforce=False)
    print(hits[0]["text"])  # Pilot capacity: 12
```

The same directory and agent ID reopen the same memory. Separate files scope routine searches to one agent. They do not restrict code with filesystem access. Use synthetic data and review proposals before sharing them.

## What does the council add?

In the [offline comparison](docs/experiment.md), one planner and a two-agent council both solved all eight cases. The council used seven response calls per case instead of one. The experiment lets you examine that trade-off and see when missing evidence changes an answer.

[Setup and model connections](docs/guide.md) · [Memory and retrieval](docs/storage.md) · [Council API](docs/council.md) · [Contributing](CONTRIBUTING.md) · [MIT](LICENSE)
