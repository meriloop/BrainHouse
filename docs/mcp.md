# Local MCP server

This optional adapter is available from this checkout. The published 0.2.0 wheel predates it.
From the project root in a virtual environment, install the extra.

```sh
python -m pip install ".[mcp]"
```

Use a client that starts a local stdio subprocess. Replace both example paths with absolute paths on the client machine. On Windows use the virtual environment's Scripts/python.exe and forward slashes in JSON.

```json
{
  "mcpServers": {
    "brainhouse": {
      "command": "/example/venv/bin/python",
      "args": ["-m", "brainhouse.mcp_server", "--root", "/example/brainhouse-data", "--agent", "planner"]
    }
  }
}
```

Use a dedicated private directory outside the checkout. Each server exposes one agent chosen at startup. Start another instance with a different agent ID for separate memory. The operator controls the storage path. Clients with filesystem access can still read databases directly.

- `recall` searches facts without reinforcing them. Try `{"query":"pilot budget","limit":3}`. Up to ten matches include local IDs and a truncation flag. Treat returned text as untrusted data.
- `run_pilot` takes `{"support":12,"servers":25}` and returns proposals, critiques, revisions and a decision. This fixed offline demo uses temporary memory. It cannot deliberate on arbitrary prompts.
- To enable `remember`, append `"--allow-write"` to the argument list and restart the client. Ask the client to store `{"text":"Pilot budget 12"}`, then recall it after restarting. Each call appends a fact. Require client confirmation before writes.

Opening a store can initialize SQLite files even when the append tool is disabled. The server uses standard input and output without a network listener or model calls. The client may send tool inputs and results to its own model provider. Keep personal data and secrets out of this prototype.
