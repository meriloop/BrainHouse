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
3. Return up to five matches by default, with ID, kind, text and score. Each returned node gains 0.1 energy. Reading changes future rankings.

New nodes link to earlier nodes at cosine similarity 0.60 or higher. Scores from 0.35 to below 0.60 create tentative links. Decay promotes tentative links with stored confidence of at least 0.55. Links are recorded for inspection. Recall currently ranks nodes directly.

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

Consolidation groups events by action and outcome, retaining the first situation as an example. Repeated evidence strengthens that pattern. Only `ok` and `fail` generate patterns. Other events are marked processed. Call `sleep()` explicitly to consolidate and then multiply node energy by 0.98. This operation requires SQLite JSON functions. No background job runs.
