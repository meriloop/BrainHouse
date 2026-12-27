import json
from http.client import HTTPConnection
from pathlib import Path
from threading import Thread

import pytest

from brainhouse import Agent
from brainhouse.session import SourceMismatch, session
from brainhouse.studio import Studio, main


def test_port_collision_preserves_original_listener(capsys, monkeypatch):
    with Studio(0) as original:
        thread = Thread(target=original.serve_forever, args=(0.01,))
        thread.start()
        try:

            def unexpected(server):
                pytest.fail("Two Studio listeners bound the same port")

            monkeypatch.setattr(Studio, "serve_forever", unexpected)
            with pytest.raises(SystemExit) as error:
                main(["--port", str(original.server_port)])
            assert error.value.code == 2
            message = capsys.readouterr().err
            assert "--port 0" in message and "Traceback" not in message
            conn = HTTPConnection(original.host, timeout=3)
            try:
                conn.request("GET", "/")
                assert conn.getresponse().status == 200
            finally:
                conn.close()
        finally:
            original.shutdown()
            thread.join()


def test_cli_automatic_port_and_invalid_input(monkeypatch, capsys):
    hosts = []
    monkeypatch.setattr(Studio, "serve_forever", lambda server: hosts.append(server.host))
    main(["--port", "0"])
    assert hosts[0].startswith("127.0.0.1:") and not hosts[0].endswith(":0")
    assert "http://" + hosts[0] in capsys.readouterr().out
    for invalid in ("65536", "-1", "discard-me"):
        with pytest.raises(SystemExit):
            main(["--port", invalid])
        message = capsys.readouterr().err
        assert "0 to 65535" in message and "discard-me" not in message
    assert len(hosts) == 1


@pytest.mark.parametrize("support,servers", [(0, 5), (12, 25), (40, 25), (999, 999)])
def test_session(support, servers):
    frames = []
    result = session(support, servers, frames.append)
    assert result["synthesis"] == f"Invite {min(support, servers)} users."
    start, recall, _, other = frames[:4]
    for name, event in [("support", recall), ("servers", other)]:
        memory = start["memory"][name]
        assert memory["edges"]
        assert memory["nodes"][0]["energy"] == 0.95
        assert event["memory"][name]["nodes"][0]["energy"] == 1.05
        assert 1 in {hit["id"] for hit in event["hits"]}
        episode = frames[-1]["memory"][name]["nodes"][-1]
        assert frames[-1]["episodes"][name] == episode["id"]
        assert json.loads(episode["text"])["synthesis"] == result["synthesis"]
    assert recall["memory"]["servers"] == start["memory"]["servers"]
    assert "vec" not in json.dumps(frames)


@pytest.mark.parametrize("team", ["support", "servers"])
@pytest.mark.parametrize("change", ["omit", "reverse", "score", "invalid"])
def test_unconfirmed_save_on_changed_sources(monkeypatch, team, change):
    learn = Agent.learn

    def altered(agent, text, kind="fact", *, meta=None):
        if agent.name == team and kind == "episode":
            hits = meta["proposal_sources"]
            if change == "omit":
                meta = None
            elif change == "reverse":
                hits.reverse()
            elif change == "invalid":
                hits[0]["id"] = -1
            else:
                hits[0]["score"] = 0
        return learn(agent, text, kind, meta=meta)

    monkeypatch.setattr(Agent, "learn", altered)
    frames = []
    with pytest.raises(SourceMismatch):
        session(12, 25, frames.append)
    assert frames[-1]["stage"] == "synthesize"
    assert frames[-1]["text"] == "Invite 12 users."
    assert all(event["stage"] != "saved" for event in frames)


def test_studio_loopback():
    with Studio(0, interval=0) as server:
        thread = Thread(target=server.serve_forever, args=(0.01,))
        thread.start()

        def request(path, body=None, **headers):
            conn = HTTPConnection(server.host, timeout=3)
            try:
                conn.request("GET" if body is None else "POST", path, body, headers)
                response = conn.getresponse()
                return response.status, response.read()
            finally:
                conn.close()

        try:
            for path in ["/", "/studio.js", "/studio.css"]:
                status, data = request(path)
                assert status == 200 and data
            assert request("/../pyproject.toml")[0] == 404
            assert request("/", Host="untrusted.invalid")[0] == 403
            body = json.dumps({"support": 25, "servers": 8})
            headers = {"Content-Type": "application/json", "Origin": "http://" + server.host}
            assert request("/run", body)[0] == 403
            assert request("/run", body, **(headers | {"Origin": "null"}))[0] == 403
            duplicate = '{"support":12,"supp\\u006frt":25,"servers":8}'
            for path in ("/run", "/reference"):
                assert request(path, duplicate, **headers)[0] == 400
            for bad in ["{}", "[]", "x", body.replace("25", "true"), body.replace("8", "-8")]:
                assert request("/run", bad, **headers)[0] == 400
            with server.busy:
                assert request("/run", body, **headers)[0] == 409
                assert request("/reference", body, **headers)[0] == 200
            with server.verifying:
                assert request("/reference", body, **headers)[0] == 409
            status, stream = request("/run", body, **headers)
            assert status == 200
            events = [json.loads(line) for line in stream.splitlines()]
            assert events[-2]["text"] == "Invite 8 users."
            assert events[-1]["stage"] == "saved"
            assert request("/reference", body)[0] == 403
            assert request("/reference", "[]", **headers)[0] == 400
            status, reference = request("/reference", body, **headers)
            assert status == 200
            assert json.loads(reference) == events
            for bad in (0, 12, True, 2.5, "3", None):
                payload = json.dumps(dict(support=25, servers=8, length=bad))
                assert request("/reference", payload, **headers)[0] == 400
            for length in range(1, 12):
                payload = json.dumps(dict(support=25, servers=8, length=length))
                assert request("/run", payload, **headers)[0] == 400
                status, prefix = request("/reference", payload, **headers)
                assert status == 200
                assert json.loads(prefix) == events[:length]
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.parametrize("bad", [None, "1", [True], [-1], [1000], [3.5], [1] * 8])
def test_replay_numbers_are_bounded(bad):
    from brainhouse.session import RecordedModel

    with pytest.raises(ValueError):
        RecordedModel("local", bad)
    with pytest.raises(ValueError):
        RecordedModel("offline", [])


def test_published_recording_matches_reconstructed_events():
    """Check every public field without a browser, model or Git checkout."""
    from brainhouse.session import RecordedModel

    sample = Path(__file__).resolve().parents[1] / "docs" / "pilot-over-capacity.json"
    expected = json.loads(sample.read_bytes())
    events = []
    session(12, 25, events.append, model=RecordedModel("local", [12, 20, 14, 16, 14, 17, 14]))
    # JSON converts SQLite integer keys in the source maps to strings.
    assert json.loads(json.dumps(events)) == expected


def test_recording_reconstructs_every_prefix():
    from brainhouse.session import EndOfRecording, RecordedModel

    counts = [10, 25, 8, 17, 9, 15, 8]
    original = []
    session(10, 25, original.append, model=RecordedModel("local", counts))
    for length in range(1, len(original) + 1):
        n = sum(
            e["stage"] in {"propose", "critique", "revise", "synthesize"}
            for e in original[:length]
        )
        copy = []
        try:
            session(10, 25, copy.append, model=RecordedModel("local", counts[:n]))
        except EndOfRecording:
            assert n < 7
        assert original[:length] == copy[:length]
