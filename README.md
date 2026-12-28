![Two studies and a shared meeting room overlooking the mountains at dusk](docs/house.png)

<h1 align="center">BrainHouse</h1>
<p align="center">A Python research prototype for AI agents with separate SQLite memories and a shared decision process.</p>
<p align="center"><samp>0.2.0 &nbsp; / &nbsp; Python 3.11+ &nbsp; / &nbsp; standard library &nbsp; / &nbsp; MIT</samp></p>

<p align="center"><strong>English</strong> · <a href="README.es.md">Español</a> · <a href="README.zh-CN.md">简体中文</a></p>

How many people can you invite to a pilot? Support knows how many people it can onboard. The server team knows how much traffic it can handle. Each agent keeps its own facts in SQLite, proposes a number independently, reviews the other proposal and revises its position. An arbiter makes the final call.

[Watch the 36-second demo](docs/studio.mp4) · [Full guide](docs/guide.md) · [Studio](docs/studio.md) · [Basalt](docs/studio.md#try-a-local-server-for-one-session)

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

**Play example** replays a local model run that recommended 14 invitations despite a limit of 12. Follow the discussion to see where the number changed. **Export JSON** saves the public timeline. **Open JSON** replays it without calling a model.

Studio uses temporary databases and a fixed scenario. For your own tasks, use the Python API with a persistent directory and your own response functions.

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
