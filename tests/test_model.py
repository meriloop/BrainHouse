"""Exercise the wire protocol only against a disposable loopback fixture."""

import json
from dataclasses import replace
from http.client import HTTPConnection
from threading import Event, Thread

import pytest

from brainhouse.model import ModelReviewer, PilotModel, ProviderError
from brainhouse.studio import Studio


def test_unmeasured_control_only_carries_the_untagged_measurement():
    from unittest.mock import Mock

    model = Mock()
    model.count.return_value = 22
    reviewer = ModelReviewer(model, "support", allow_unmeasured=True)
    tagged = "Pilot capacity for support: 9"
    reviewer("propose", "Pilot capacity: 0\n" + tagged)
    assert reviewer.measurement == 0
    reviewer("propose", tagged)
    assert reviewer.measurement is None
    reviewer("revise", "Review the proposal")
    assert "measured capacity: unavailable." in model.count.call_args.args[1]


def test_offline_ignores_environment(monkeypatch):
    monkeypatch.setenv("BRAINHOUSE_ORIGIN", "invalid")
    assert PilotModel.configured("offline") is None
    with pytest.raises(ValueError):
        PilotModel.configured("local")


@pytest.mark.parametrize(
    "mode,origin",
    [
        ("local", "http://example.invalid"),
        ("local", "http://127.0.0.1:0"),
        ("local", "http://127.0.0.1:99999"),
        ("local", "http://127.0.0.1/path"),
        ("local", "http://127.0.0.1?model=x"),
        ("cloud", "http://example.invalid"),
        ("cloud", "https://example.invalid#fragment"),
        ("cloud", "https://example.invalid/path"),
        ("other", "https://example.invalid"),
    ],
)
def test_invalid_provider_configuration(mode, origin):
    with pytest.raises(ValueError):
        PilotModel(mode, origin, "fixture")


def test_local_model_rejects_explicit_or_inherited_cloud_credentials(endpoint):
    marker = "fixture-only"
    cloud = PilotModel("cloud", "https://example.invalid", "fixture", credential=marker)
    with pytest.raises(ValueError, match="cloud mode") as inherited:
        replace(cloud, mode="local", origin=endpoint.origin)
    with pytest.raises(ValueError, match="cloud mode") as direct:
        PilotModel("local", endpoint.origin, "fixture", credential=marker)
    assert marker not in str(inherited.value) + str(direct.value) + repr(cloud)
    assert not endpoint.calls
    local = replace(cloud, mode="local", origin=endpoint.origin, credential="")
    endpoint.replies = ['{"count": 0}']
    assert local.count("propose", "Pilot capacity: 0") == 0
    assert len(endpoint.calls) == 1 and not endpoint.calls[0][1]


def test_cloud_run_needs_explicit_confirmation(monkeypatch):
    from unittest.mock import Mock

    transport = Mock()
    monkeypatch.setattr("brainhouse.model.HTTPSConnection", transport)
    model = PilotModel("cloud", "https://example.invalid", "fixture")
    with Studio(0, interval=0, model=model) as server:
        thread = Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        try:
            for flag in (None, "cancelled"):
                headers = {
                    "Origin": "http://" + server.host,
                    "Content-Type": "application/json",
                }
                if flag:
                    headers["X-BrainHouse-Cloud"] = flag
                conn = HTTPConnection(server.host, timeout=4)
                try:
                    conn.request("POST", "/run/cloud", '{"support":12,"servers":25}', headers)
                    assert conn.getresponse().status == 403
                finally:
                    conn.close()
            transport.assert_not_called()
        finally:
            server.shutdown()
            thread.join()


def test_model_run_and_offline_reference(endpoint, monkeypatch):
    endpoint.replies = [json.dumps({"count": n}) for n in (12, 25, 12, 25, 12, 12, 9)]
    monkeypatch.setenv("BRAINHOUSE_ORIGIN", endpoint.origin)
    monkeypatch.setenv("BRAINHOUSE_MODEL", "fixture")
    monkeypatch.setenv("BRAINHOUSE_API_KEY", "fixture-only")
    model = PilotModel.configured("local")
    assert not model.credential
    assert endpoint.origin not in repr(model)
    with Studio(0, interval=0, model=model) as server:
        thread = Thread(target=server.serve_forever, args=(0.01,))
        thread.start()

        def request(path):
            conn = HTTPConnection(server.host, timeout=4)
            try:
                if path == "/":
                    conn.request("GET", path)
                else:
                    headers = {
                        "Origin": "http://" + server.host,
                        "Content-Type": "application/json",
                    }
                    conn.request(
                        "POST", path, json.dumps({"support": 12, "servers": 25}), headers
                    )
                response = conn.getresponse()
                return response.status, response.read()
            finally:
                conn.close()

        try:
            assert b'data-mode="local"' in request("/")[1]
            assert request("/run")[0] == 403
            assert request("/run/cloud")[0] == 403
            assert json.loads(request("/reference")[1])[0]["mode"] == "offline"
            assert not endpoint.calls
            status, data = request("/run/local")
            assert status == 200
            events = [json.loads(line) for line in data.splitlines()]
            assert events[0]["mode"] == "local"
            # A deliberately suboptimal model choice must survive without correction.
            assert events[-2]["text"] == "Invite 9 users."
            assert b"discard-me" not in data and b"fixture" not in data
            assert endpoint.origin.encode() not in data
            assert len(endpoint.calls) == 7
            for path, auth, payload in endpoint.calls:
                assert path == "/v1/chat/completions" and not auth
                assert payload["model"] == "fixture"
                assert "fixture-only" not in json.dumps(payload)
                assert payload["temperature"] == 0 and payload["stream"] is False
                assert [msg["role"] for msg in payload["messages"]] == ["system", "user"]
            prompts = [call[2]["messages"][1]["content"] for call in endpoint.calls]
            assert "Pilot capacity: 25" not in prompts[0]
            assert "Pilot capacity: 12" not in prompts[1]
            assert "earlier proposal: 12" in prompts[2]
            memory_texts = {
                node["text"]
                for store in events[0]["memory"].values()
                for node in store["nodes"]
            }
            for prompt, limit in zip(prompts[2:6], (12, 25, 12, 25), strict=True):
                assert f"Your team's measured capacity: {limit}." in prompt
                assert all(text not in prompt for text in memory_texts)
            assert prompts[-1].endswith("support: 12\nservers: 25")
            assert "verified" not in prompts[-1]
            assert all("Measured limits" not in p for p in prompts[:-1])
            endpoint.replies = ["discard-me"]
            error = request("/run/local")[1]
            assert json.loads(error.splitlines()[-1]) == {
                "stage": "error",
                "code": "provider",
                "operation": "propose",
                "reason": "invalid",
            }
            assert b"discard-me" not in error
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.parametrize(
    "content",
    [
        '{"count":true}',
        '{"count":-1}',
        '{"count":1000}',
        '{"count":1,"count":2}',
        '{"count":1,"note":"discard-me"}',
        '<think>discard-me</think>{"count":1}',
        "x" * 66000,
        None,
    ],
    ids=["bool", "negative", "large", "duplicate", "extra", "markup", "oversize", "null"],
)
def test_reject_unstructured_model_output(endpoint, content):
    endpoint.replies = [content]
    with pytest.raises(ProviderError) as exc:
        PilotModel("local", endpoint.origin, "fixture").count("propose", "pilot")
    assert exc.value.__context__ is None
    assert exc.value.reason == "invalid"
    assert "discard-me" not in str(exc.value)


def test_only_local_assessment_accepts_explicit_abstention(endpoint):
    model = PilotModel("local", endpoint.origin, "fixture")
    with pytest.raises(ValueError):
        PilotModel("cloud", "https://example.invalid", "fixture").assess("pilot")
    with pytest.raises(ValueError):
        model.count("assess", "pilot")
    assert not endpoint.calls
    missing = '{"count": null}'
    endpoint.replies = [missing, missing, '{"count":0}', None, '{"count":null,"extra":1}']
    with pytest.raises(ProviderError):
        model.count("synthesize", "pilot")
    assert model.assess("pilot") is None
    assert model.assess("pilot") == 0
    for _ in range(2):
        with pytest.raises(ProviderError) as exc:
            model.assess("pilot")
        assert exc.value.reason == "invalid"
    instructions = [payload["messages"][0]["content"] for _, _, payload in endpoint.calls]
    assert "null" not in instructions[0]
    assert all("or null" in instruction for instruction in instructions[1:])


def test_truncated_response_with_parseable_json_cannot_be_a_decision(endpoint):
    model = PilotModel("local", endpoint.origin, "fixture")
    data = json.dumps({"choices": [{"message": {"content": '{"count":7}'}}]}).encode()
    endpoint.raw_reply = data
    endpoint.reply_headers = [("Content-Length", str(len(data) + 12))]
    with pytest.raises(ProviderError) as exc:
        model.count("synthesize", "pilot")
    assert exc.value.stage == "synthesize"
    assert exc.value.reason == "unavailable"
    assert exc.value.__context__ is None
    assert len(endpoint.calls) == 1
    endpoint.reply_headers = [("Content-Length", str(len(data)))]
    assert model.count("synthesize", "pilot") == 7
    endpoint.reply_headers = [("Transfer-Encoding", "chunked")]
    endpoint.raw_reply = f"{len(data):x}\r\n".encode() + data + b"\r\n0\r\n\r\n"
    assert model.count("synthesize", "pilot") == 7


@pytest.mark.parametrize("length", ["discard-me", "+45", "-1", "0", "65537"])
def test_invalid_response_length(endpoint, length):
    endpoint.reply_headers = [("Content-Length", length)]
    endpoint.replies = ['{"count":7}']
    with pytest.raises(ProviderError) as exc:
        PilotModel("local", endpoint.origin, "fixture").count("revise", "pilot")
    assert exc.value.reason == "invalid" and "discard-me" not in str(exc.value)


@pytest.mark.parametrize(
    "extra",
    [
        ("Content-Length", "85"),
        ("Transfer-Encoding", "chunked"),
    ],
)
def test_reject_ambiguous_model_response_length(endpoint, extra):
    endpoint.reply_headers = [("Content-Length", "85"), extra]
    endpoint.replies = ['{"count":7}']
    with pytest.raises(ProviderError) as exc:
        PilotModel("local", endpoint.origin, "fixture").count("propose", "pilot")
    assert exc.value.reason == "invalid"


@pytest.mark.parametrize("stage", ["propose", "assess"])
@pytest.mark.parametrize("counts", [[5, 14], [14, 5], [5, 5], [None, 5]])
def test_single_model_call_requires_exactly_one_choice(endpoint, counts, stage):
    endpoint.raw_reply = json.dumps(
        {
            "choices": [
                {"message": {"role": "assistant", "content": json.dumps({"count": n})}}
                for n in counts
            ],
        }
    ).encode()
    model = PilotModel("local", endpoint.origin, "fixture")
    with pytest.raises(ProviderError) as exc:
        if stage == "assess":
            model.assess("pilot")
        else:
            model.count(stage, "pilot")
    assert exc.value.stage == stage and exc.value.reason == "invalid"
    assert exc.value.__context__ is None
    assert len(endpoint.calls) == 1


@pytest.mark.parametrize("role", ["user", "system", "tool", None])
def test_model_reply_cannot_attribute_a_vote_to_another_role(endpoint, role):
    message = {"role": role, "content": '{"count":5}'}
    endpoint.raw_reply = json.dumps({"choices": [{"message": message}]}).encode()
    with pytest.raises(ProviderError) as exc:
        PilotModel("local", endpoint.origin, "fixture").count("revise", "pilot")
    assert exc.value.reason == "invalid"


@pytest.mark.parametrize(
    "extra",
    [
        {"refusal": "fixture-only"},
        {"tool_calls": [{"type": "function", "function": {"name": "fixture-only"}}]},
        {"function_call": {"name": "fixture-only", "arguments": "{}"}},
    ],
)
@pytest.mark.parametrize("assess", [False, True])
def test_non_answer_metadata_cannot_become_a_vote_or_abstention(endpoint, extra, assess):
    model = PilotModel("local", endpoint.origin, "fixture")
    message = {
        "role": "assistant",
        "content": json.dumps({"count": None if assess else 5}),
        **extra,
    }
    choice = {"message": message, "finish_reason": "stop"}
    endpoint.raw_reply = json.dumps({"choices": [choice]}).encode()
    with pytest.raises(ProviderError) as exc:
        if assess:
            model.assess("pilot")
        else:
            model.count("synthesize", "pilot")
    assert exc.value.reason == "invalid" and exc.value.__context__ is None
    assert "fixture-only" not in str(exc.value)
    assert len(endpoint.calls) == 1


@pytest.mark.parametrize("assess", [False, True])
@pytest.mark.parametrize("fault", ["response", "choice", "message", "spacing", "length"])
def test_conflicting_reply_cannot_authorize_a_vote_or_abstention(endpoint, assess, fault):
    model = PilotModel("local", endpoint.origin, "fixture")
    message = {"content": json.dumps({"count": None if assess else 14})}
    choice = {"message": message, "finish_reason": "stop"}
    response = {"choices": [choice]}
    if fault == "spacing":
        message["content"] = "\u00a0" + message["content"]
    elif fault == "length":
        choice["finish_reason"] = "length"
    else:
        part = {"response": response, "choice": choice, "message": message}[fault]
        part["error"] = {"message": "discard-me"}
    endpoint.raw_reply = json.dumps(response).encode()
    with pytest.raises(ProviderError) as exc:
        if assess:
            model.assess("pilot")
        else:
            model.count("synthesize", "pilot")
    assert exc.value.stage == ("assess" if assess else "synthesize")
    assert exc.value.reason == "invalid" and exc.value.__context__ is None
    assert "discard-me" not in str(exc.value)
    assert len(endpoint.calls) == 1


def test_single_assistant_choice_preserves_public_vote(endpoint):
    message = {"role": "assistant", "reasoning_content": "discard-me"}
    message.update(refusal=None, tool_calls=[], function_call=None, error=None)
    message["content"] = '\t{ "count"\r\n: 0 }\n'
    choice = {"message": message, "finish_reason": "stop", "index": 0, "error": None}
    endpoint.raw_reply = json.dumps({"choices": [choice], "error": None}).encode()
    assert PilotModel("local", endpoint.origin, "fixture").count("propose", "pilot") == 0


def test_duplicate_provider_content_is_ambiguous(endpoint):
    endpoint.raw_reply = (
        rb'{"choices":[{"message":{"content":"discard-me","cont\u0065nt":"{\"count\":5}"}}]}'
    )
    with pytest.raises(ProviderError) as exc:
        PilotModel("local", endpoint.origin, "fixture").count("propose", "pilot")
    assert exc.value.reason == "invalid"
    assert exc.value.__context__ is None
    assert "discard-me" not in str(exc.value)


@pytest.mark.parametrize("status,reason", [(400, "rejected"), (503, "unavailable")])
def test_model_status_categories(endpoint, status, reason):
    endpoint.status = status
    endpoint.replies = ["discard-me"]
    with pytest.raises(ProviderError) as exc:
        PilotModel("local", endpoint.origin, "fixture").count("revise", "pilot")
    assert exc.value.reason == reason
    assert exc.value.stage == "revise"
    assert "discard-me" not in str(exc.value)


def test_cloud_transport_is_explicit_and_redirect_is_not_followed(monkeypatch):
    from unittest.mock import Mock

    transport = Mock()
    response = transport.return_value.getresponse.return_value
    response.status = 302
    monkeypatch.setattr("brainhouse.model.HTTPSConnection", transport)
    monkeypatch.setenv("BRAINHOUSE_ORIGIN", "https://example.invalid")
    monkeypatch.setenv("BRAINHOUSE_MODEL", "fixture")
    monkeypatch.setenv("BRAINHOUSE_API_KEY", "fixture-only")
    model = PilotModel.configured("cloud")
    with pytest.raises(ProviderError, match="rejected") as exc:
        model.count("propose", "pilot")
    assert exc.value.reason == "rejected"
    transport.assert_called_once_with("example.invalid", None, timeout=30)
    transport.return_value.request.assert_called_once()
    _, _, body, headers = transport.return_value.request.call_args.args
    assert headers["Authorization"] == "Bearer " + model.credential
    assert b"fixture-only" not in body
    assert "fixture-only" not in str(exc.value) + repr(model)
    response.read.assert_not_called()
    transport.return_value.close.assert_called_once()


def test_stop_during_connection_prevents_sending_prompt(endpoint, monkeypatch):
    stopped = Event()
    connect = HTTPConnection.connect

    def stop_after_connect(client):
        connect(client)
        stopped.set()

    monkeypatch.setattr(HTTPConnection, "connect", stop_after_connect)
    endpoint.replies = ['{"count":12}']
    model = PilotModel("local", endpoint.origin, "fixture", cancelled=stopped.is_set)
    with pytest.raises(ProviderError, match="Session stopped"):
        model.count("propose", "pilot")
    assert stopped.is_set()
    assert not endpoint.calls


@pytest.mark.parametrize("stall", ["headers", "body"])
def test_stop_interrupts_stalled_model_and_allows_next_session(endpoint, stall):
    endpoint.stall = stall
    endpoint.started, endpoint.closed = Event(), Event()
    model = PilotModel("local", endpoint.origin, "fixture")
    with Studio(0, interval=0, model=model) as server:
        thread = Thread(target=server.serve_forever, args=(0.01,))
        thread.start()

        def request():
            conn = HTTPConnection(server.host, timeout=4)
            conn.request(
                "POST",
                "/run/local",
                json.dumps({"support": 12, "servers": 25}),
                {"Origin": "http://" + server.host, "Content-Type": "application/json"},
            )
            return conn, conn.getresponse()

        try:
            conn, response = request()
            try:
                assert response.status == 200
                assert json.loads(response.readline())["stage"] == "task"
                assert json.loads(response.readline())["stage"] == "recall"
                assert endpoint.started.wait(2)
            finally:
                response.close()
                conn.close()
            assert endpoint.closed.wait(2)
            assert server.busy.acquire(timeout=2)
            server.busy.release()
            assert len(endpoint.calls) == 1
            endpoint.stall = False
            endpoint.replies = [json.dumps({"count": 12})] * 7
            conn, response = request()
            try:
                assert response.status == 200
                assert json.loads(response.read().splitlines()[-1])["stage"] == "saved"
            finally:
                response.close()
                conn.close()
            assert len(endpoint.calls) == 8
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.parametrize("tagged", [False, True])
def test_model_reviewer_blocks_missing_and_duplicate_measurements(endpoint, tagged):
    from brainhouse.pilot import MissingCapacity

    model = PilotModel("local", endpoint.origin, "synthetic-provider")
    with pytest.raises(TypeError, match="allow_unmeasured"):
        ModelReviewer(model, "support", allow_unmeasured=1)
    reviewer = ModelReviewer(model, "support", tagged=tagged)
    label = "Pilot capacity for support: " if tagged else "Pilot capacity: "
    endpoint.replies = ['{"count":14}', '{"count":0}']
    reviewer("propose", label + "14")
    for invalid in (
        "Pilot capacity for servers: 4",
        label + "14\n" + label + "5",
        label + "5\n" + label + "5",
    ):
        with pytest.raises(MissingCapacity):
            reviewer("propose", invalid)
        assert reviewer.measurement is reviewer.proposal is None
        for stage in ("critique", "revise"):
            with pytest.raises(MissingCapacity):
                reviewer(stage, "Peer recommends 5.")
        assert len(endpoint.calls) == 1
    reviewer("propose", label + "0")
    assert reviewer.measurement == reviewer.proposal == 0
    assert len(endpoint.calls) == 2
