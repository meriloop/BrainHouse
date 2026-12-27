# Council studio

Run `python -m brainhouse.studio` and open [the loopback studio](http://127.0.0.1:8765).
Close the server with Ctrl+C. All assets ship with the package. The server binds only
to the IPv4 loopback address and accepts one pilot at a time.

## Follow a decision

1. Set Support to 12 and Servers to 25, then select **Run council**.
2. Switch between agents. Each has its own temporary SQLite store. A record ID is
   meaningful only within that agent. Select a circle to see its source and energy.
   Dashed edges mark tentative similarity. Gold marks the latest recall for that agent.
3. Select **Decision** after the final save. Its buttons revisit the records recalled
   before the proposal. Retrieval alone does not establish that a record influenced
   the outcome. The offline rules use the numeric capacity record.
4. Raise Support to 40 and run again. The binding constraint moves to Servers.
   Each run starts from a fresh pair of stores. The delay between events is for reading,
   so the timeline does not measure inference latency.

## Export and reopen

**Stop** disconnects the live stream or pauses playback. The slider shows the graph
as of the selected event. **Export JSON** saves the entire captured sequence, including
events after the slider position. Stopped runs may contain only a prefix.

**Open JSON** accepts offline pilot exports up to 256 KiB. The browser sends only
the two integer limits to the local reference endpoint. It compares all parsed events
against a fresh deterministic run, including node weights, links and replies. A matching
prefix is marked partial. On a mismatch the current timeline stays intact. This checks
reproducibility with the installed rules, not authorship or the origin of a file.
No arbitrary database, prompt, or provider settings can be loaded from an export.

## Browser regression check

Install the development extras and Playwright, then select an installed browser.
Set `BRAINHOUSE_BROWSER=chrome` for Google Chrome or `BRAINHOUSE_BROWSER=chromium`
for Playwright Chromium. Run `python -m pytest tests/test_browser.py`.
The check uses an ephemeral port, a fresh headless browser context and synthetic limits.
