import hashlib
import io
import json
from email.message import Message
from http.client import HTTPConnection
from pathlib import Path
from threading import Thread

import pytest

from brainhouse import Agent
from brainhouse.session import SourceMismatch, session
from brainhouse.studio import Handler, Studio, main


@pytest.mark.parametrize(
    "extra,consumed",
    [
        (None, 2),
        (("Content-Length", "2"), 0),
        (("Transfer-Encoding", "chunked"), 0),
        (("Expect", "100-continue"), 0),
    ],
)
def test_refuse_before_discarding_small_request_body(extra, consumed):
    handler = object.__new__(Handler)
    handler.path = "/run/cloud"
    handler.headers = Message()
    handler.headers["Content-Length"] = "002"
    if extra:
        handler.headers[extra[0]] = extra[1]
    handler.rfile = io.BytesIO(b"{}trailing")
    replies = []
    handler.send_error = lambda code: replies.append((code, handler.rfile.tell()))
    with Studio(0) as server:
        handler.server = server
        handler.do_POST()
    assert replies == [(403, 0)]
    assert handler.rfile.tell() == consumed


@pytest.mark.parametrize("lengths", [("29",), ("27", "27"), ("+27",), ("999999",)])
def test_invalid_or_incomplete_body_cannot_start_run(lengths):
    handler = object.__new__(Handler)
    handler.path = "/run"
    handler.headers = Message()
    handler.headers["Content-Type"] = "application/json"
    for length in lengths:
        handler.headers["Content-Length"] = length
    handler.rfile = io.BytesIO(b'{"support":12,"servers":25}')
    replies = []
    handler.send_error = replies.append
    with Studio(0) as server:
        handler.server = server
        handler.headers["Host"] = server.host
        handler.headers["Origin"] = "http://" + server.host
        handler.do_POST()
    assert replies == [400]


def test_cleanup_does_not_replace_stream_failure(monkeypatch):
    from tempfile import TemporaryDirectory

    cleanups = []

    class FailingCleanup(TemporaryDirectory):
        def cleanup(self):
            super().cleanup()
            cleanups.append(True)
            raise PermissionError("discard-me")

    def disconnect(event):
        raise ConnectionAbortedError

    monkeypatch.setattr("brainhouse.session.TemporaryDirectory", FailingCleanup)
    with pytest.raises(ConnectionAbortedError) as error:
        session(12, 25, disconnect)
    assert error.value.__notes__ == ["Temporary house cleanup also failed."]
    assert cleanups == [True]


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


@pytest.mark.parametrize("damage", ["duplicate", "other", "substitute", "label"])
def test_studio_checks_seed(monkeypatch, damage):
    from brainhouse.session import seed_memory

    def altered(brain, name, limit):
        labels = seed_memory(brain, name, limit)
        if name == "servers":
            if damage == "label":
                labels[1] = "unexpected"
            elif damage == "substitute":
                brain.db.execute("UPDATE nodes SET text='unexpected' WHERE id=6")
                brain.db.commit()
            else:
                brain.add(
                    "Pilot capacity: 4" if damage == "duplicate" else "unexpected", "fact"
                )
        return labels

    monkeypatch.setattr("brainhouse.session.seed_memory", altered)
    frames = []
    with pytest.raises(SourceMismatch) as exc:
        session(12, 25, frames.append)
    assert frames == []
    assert "unexpected" not in str(exc.value)


@pytest.mark.parametrize("after", ["task", "synthesize"])
def test_studio_checks_late_insert(monkeypatch, after):
    from brainhouse.session import seed_memory

    stores = {}

    def collect(brain, name, limit):
        stores[name] = brain
        return seed_memory(brain, name, limit)

    frames = []

    def publish(frame):
        frames.append(frame)
        if frame["stage"] == after:
            stores["servers"].add("unexpected", "note")

    monkeypatch.setattr("brainhouse.session.seed_memory", collect)
    with pytest.raises(SourceMismatch):
        session(12, 25, publish)
    assert frames[-1]["stage"] == after
    assert "unexpected" not in json.dumps(frames)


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


@pytest.mark.parametrize("team", ["support", "servers"])
@pytest.mark.parametrize(
    "field", ["task", "synthesis", "my_final", "critiques_received", "extra", "duplicate"]
)
def test_unconfirmed_save_on_changed_episode(monkeypatch, team, field):
    learn = Agent.learn

    def altered(agent, text, kind="fact", *, meta=None):
        if agent.name == team and kind == "episode":
            episode = json.loads(text)
            if field == "duplicate":
                text = '{"task":"discard-me",' + text[1:]
            else:
                episode[field] = (
                    ["discard-me"] if field == "critiques_received" else "discard-me"
                )
                text = json.dumps(episode)
        return learn(agent, text, kind, meta=meta)

    monkeypatch.setattr(Agent, "learn", altered)
    frames = []
    with pytest.raises(SourceMismatch) as exc:
        session(12, 25, frames.append)
    assert len(frames) == 10 and frames[-1]["stage"] == "synthesize"
    assert "discard-me" not in json.dumps(frames) + str(exc.value)


@pytest.mark.parametrize("damage", ["private_metadata", "unbound_receipt", "retired"])
def test_studio_only_confirms_current_records_and_keeps_metadata_private(monkeypatch, damage):
    from uuid import uuid4

    marker = uuid4()
    learn = Agent.learn
    baseline = []
    session(12, 25, baseline.append)

    def altered(agent, text, kind="fact", *, meta=None):
        if kind == "episode":
            meta["internal_note"] = marker.hex
            if damage == "unbound_receipt":
                meta["selected_receipt"] = [meta["proposal_sources"][0]["id"], marker.hex]
        nid = learn(agent, text, kind, meta=meta)
        if kind == "episode" and damage == "retired":
            agent.retire_episode(nid)
        return nid

    monkeypatch.setattr(Agent, "learn", altered)
    frames = []
    if damage == "private_metadata":
        session(12, 25, frames.append)
        assert frames == baseline
    else:
        with pytest.raises(SourceMismatch) as exc:
            session(12, 25, frames.append)
        assert marker.hex not in str(exc.value)
        assert frames == baseline[:-1]
    assert marker.hex not in json.dumps(frames)

    # The browser reopens a partial file by requesting only its public prefix.
    with Studio(0, interval=0) as server:
        thread = Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        conn = HTTPConnection(server.host, timeout=3)
        try:
            payload = json.dumps(dict(support=12, servers=25, length=len(frames)))
            conn.request(
                "POST",
                "/reference",
                payload,
                {"Content-Type": "application/json", "Origin": "http://" + server.host},
            )
            response = conn.getresponse()
            assert response.status == 200
            assert json.loads(response.read()) == json.loads(json.dumps(frames))
        finally:
            conn.close()
            server.shutdown()
            thread.join()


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
            counts = [12, 20, 14, 16, 14, 17, 14]
            base = dict(support=12, servers=25, mode="local")
            status, full = request(
                "/reference", json.dumps(dict(base, counts=counts)), **headers
            )
            assert status == 200
            original = json.loads(full)
            assert len(original) == 11
            for bad in (
                dict(support=12, servers=25, handoff=True),
                dict(base, counts=counts, handoff=1),
                dict(base, counts=counts[:6], handoff=True),
                dict(base, counts=counts, handoff={"support": 4}),
            ):
                assert request("/reference", json.dumps(bad), **headers)[0] == 400
            for length, n in enumerate((0, 0, 1, 1, 2, 3, 4, 5, 6, 7, 7), start=1):
                for size in range(max(0, n - 1), min(7, n + 1) + 1):
                    payload = json.dumps(dict(base, length=length, counts=counts[:size]))
                    status, prefix = request("/reference", payload, **headers)
                    if size == n:
                        assert status == 200
                        assert json.loads(prefix) == original[:length]
                    else:
                        assert status == 400
            status, legacy = request(
                "/reference", json.dumps(dict(base, counts=counts[:1])), **headers
            )
            assert status == 200
            assert json.loads(legacy) == original[:4]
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


@pytest.mark.parametrize(
    "mode,expected",
    [
        ("offline", "2a0b0ddcf10ab785836aaa03af1d9805a68df4a3bb0232a307b967c3d96380cc"),
        ("local", "1df207e97b3f4c3a05b581aac2d8b824ab51c6fc0964a87f717b502d97080540"),
        ("cloud", "08b2fe6c12f40b6d0157d53daadb43947a0870932d098b394f62036f381c4fa3"),
    ],
)
def test_schema_one_compatibility(mode, expected):
    """Pin the first offline and model Studio implementations, including graph snapshots."""
    from brainhouse.session import RecordedModel

    logs = []
    for a, b in [(0, 999), (999, 0), (12, 25), (40, 25), (5, 5), (999, 999)]:
        model = None if mode == "offline" else RecordedModel(mode, [12, 20, 14, 16, 14, 17, 14])
        frames = []
        session(a, b, frames.append, model=model)
        logs.append(frames)
    # Round-trip integer source IDs through JSON object keys before sorting.
    wire = json.dumps(json.loads(json.dumps(logs)), sort_keys=True, separators=(",", ":"))
    assert hashlib.sha256(wire.encode()).hexdigest() == expected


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
