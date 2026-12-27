![Two studies and a shared meeting room overlooking the mountains at dusk](docs/house.png)

<h1 align="center">BrainHouse</h1>
<p align="center">Give each agent its own SQLite memory. Bring them together for a decision.</p>
<p align="center"><samp>Python 3.11+ &nbsp; / &nbsp; standard library &nbsp; / &nbsp; MIT</samp></p>

<p align="center"><strong>English</strong> · <a href="README.es.md">Español</a> · <a href="README.zh-CN.md">简体中文</a></p>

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

## Keep memory local

Install from a local checkout with `python -m pip install .` to use BrainHouse in another project. Each agent ID selects a directory under the house root. Reuse the same root and ID to resume a session.

```python
from brainhouse import Agent, House

house = House("data")
with Agent(house.apartment("alice")) as alice:
    alice.learn("Kestrel launches on Tuesday.")

with Agent(house.apartment("alice")) as alice:
    print(alice.recall("Kestrel")[0]["text"])
    # Kestrel launches on Tuesday.
```

## Share a decision

Pass each agent a function that takes a stage and a prompt and returns text. Bring your own model client or use a scripted function like the one in the demo.

| Stage | What gets shared |
| --- | --- |
| Propose | Each agent receives the task, its own matching memories and its own skill results. |
| Critique | Each agent reviews every other proposal. |
| Revise | Each author gets its own proposal and the feedback it received. |
| Synthesize | The arbiter receives the task and revised positions. Each agent saves an episode in its own database. |

A three-agent council makes **13 calls** to response functions. [See the callback contract and example](docs/council.md).

## Where it fits

BrainHouse is an experimental library for small, trusted Python applications. Recall uses hashed words and adjacent word pairs. It scans the local database on each query and can miss paraphrases or return unrelated matches.

**Use a fresh directory.** This edition changes the vector encoding from the original prototype. Existing vectors have no automatic migration.

Separate files keep routine searches scoped to one agent. Code with filesystem access can still read other files. A model callback can also pass information into a shared proposal. Use synthetic data when experimenting.

[Storage and behavior](docs/storage.md) · [Development guide](CONTRIBUTING.md) · [MIT license](LICENSE)
