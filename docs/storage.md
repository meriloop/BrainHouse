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

The encoder loads lazily on CPU with local files only, remote code disabled and
no Hub token. Use trusted files even in offline mode. The base package never
imports the optional library for lexical searches. This option applies to Python
agents and the retrieval probe. Studio keeps lexical recall for reproducible
pilot exports.

[Sentence-BERT](https://arxiv.org/abs/1908.10084) motivates comparing separately
encoded sentences by cosine similarity. BrainHouse accepts a batch callable,
normalizes its vectors and caches document embeddings per open Brain. A cache
entry includes the record ID and text. Closing the connection clears the cache.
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
| `lexical-fallback` | Encoder unavailable or invalid batch, whole query reranked lexically |

A failed batch clears the document cache. The next query retries the encoder.
An empty result from a working encoder stays empty. Only returned hits gain energy.

## Reproduce the retrieval probe

Run `python -m brainhouse.retrieval_probe` with the environment variable unset for
the lexical baseline. With the variable set, the same command also tests the local
encoder. Fallback cases appear separately. Timings include initial model loading
and document encoding on fresh stores, excluding database setup. Each query gets
the same six synthetic records at initial energy. The model object is reused.

The eight queries include paraphrases, a changed date and two missing answers.
The update and abstention checks draw on [LongMemEval](https://arxiv.org/abs/2410.10813).
These are original smoke tests, far too small to establish model quality.
The lexical baseline ranked the expected record first for 2 of 6 answerable
queries and in the first three for 4 of 6. Mean reciprocal rank at three was
0.50, counting misses as zero. Both missing-answer queries returned unrelated
matches. A retrieved record alone is insufficient evidence for a decision.
