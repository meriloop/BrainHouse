"""Opt-in browser checks. Set BRAINHOUSE_BROWSER to chromium or chrome."""

import json
import os
from contextlib import contextmanager
from pathlib import Path
from threading import Event, Thread
from unittest.mock import Mock

import pytest

from brainhouse.model import PilotModel
from brainhouse.studio import Studio

pytestmark = pytest.mark.skipif(
    not os.environ.get("BRAINHOUSE_BROWSER"),
    reason="set BRAINHOUSE_BROWSER to run browser tests",
)


@pytest.fixture
def studio_page():
    with open_studio() as page:
        yield page


@contextmanager
def open_studio(model=None):
    channel = os.environ["BRAINHOUSE_BROWSER"]
    from playwright.sync_api import sync_playwright

    with Studio(0, interval=0.12, model=model) as server, sync_playwright() as playwright:
        thread = Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        try:
            browser = playwright.chromium.launch(
                channel=None if channel == "chromium" else channel,
                args=["--disable-gpu"],
            )
            page = browser.new_page(viewport={"width": 1180, "height": 900})
            page.set_default_timeout(6000)
            errors = []
            page.on("pageerror", lambda _: errors.append("page error"))
            page.goto("http://" + server.host)
            yield page
            browser.close()
            assert not errors
        finally:
            server.shutdown()
            thread.join()


def test_failed_storage_setup_keeps_previous_export(studio_page, monkeypatch):
    from playwright.sync_api import expect

    def unavailable():
        raise PermissionError("discard-me")

    page = studio_page
    recording = Path(__file__).resolve().parents[1] / "docs" / "pilot-over-capacity.json"
    page.set_input_files("#file", recording)
    expect(page.locator("#status")).to_have_text("Reconstructed")
    page.fill("#support", "40")
    expect(page.locator("#draft")).to_be_visible()
    with monkeypatch.context() as patch:
        patch.setattr("brainhouse.session.TemporaryDirectory", unavailable)
        page.click("#run")
        expect(page.locator("#status")).to_have_text("Storage error")
        expect(page.locator("#notice")).to_contain_text("No new timeline")
        expect(page.locator("#draft-note")).to_contain_text("Support 12 · Servers 25")
        expect(page.locator("#limits")).to_have_text("Support 12 · Servers 25")
        expect(page.locator("#decision")).to_have_text("14")
        expect(page.locator("body")).not_to_contain_text("discard-me")
        with page.expect_download() as event:
            page.click("#save")
        assert json.loads(event.value.path().read_bytes()) == json.loads(recording.read_bytes())
    page.click("#run")
    expect(page.locator("#status")).to_have_text("Complete")
    expect(page.locator("#draft")).to_be_hidden()
    expect(page.locator("#decision")).to_have_text("25")


@pytest.fixture
def failing_cleanup():
    from tempfile import TemporaryDirectory

    class FailingCleanup(TemporaryDirectory):
        def cleanup(self):
            # Remove the fixture for real before simulating an OS error.
            super().cleanup()
            raise PermissionError("discard-me")

    return FailingCleanup


def test_cleanup_warning_keeps_verified_export_and_allows_retry(
    studio_page, monkeypatch, failing_cleanup
):
    from playwright.sync_api import expect

    page = studio_page
    source = Path(__file__).resolve().parents[1] / "docs" / "pilot-over-capacity.json"
    frames = json.loads(source.read_bytes())
    with monkeypatch.context() as patch:
        patch.setattr("brainhouse.session.TemporaryDirectory", failing_cleanup)
        page.click("#run")
        expect(page.locator("#status")).to_have_text("Cleanup warning")
        expect(page.locator("#notice")).to_contain_text("temporary files may remain")
        expect(page.locator("#partial")).to_be_hidden()
        expect(page.locator("#decision")).to_have_text("12")
        expect(page.locator("#graph g")).to_have_count(7)
        with page.expect_download() as export:
            page.click("#save")
        recording = export.value.path()
        log = json.loads(recording.read_bytes())
        assert len(log) == 11 and log[-1]["stage"] == "saved"
        assert b"discard-me" not in recording.read_bytes()
        for length in (11, 10):
            with page.expect_response("**/reference") as response:
                page.set_input_files(
                    "#file",
                    {
                        "name": "sample.json",
                        "mimeType": "application/json",
                        "buffer": json.dumps(frames[:length]).encode(),
                    },
                )
            assert response.value.status == 500
            assert response.value.body() == b""
            expect(page.locator("#status")).to_have_text("Import failed")
            expect(page.locator("#notice")).to_contain_text("Temporary files may remain")
            expect(page.locator("#decision")).to_have_text("12")
            expect(page.locator("body")).not_to_contain_text("discard-me")
    page.set_input_files("#file", recording)
    expect(page.locator("#status")).to_have_text("Verified")
    page.fill("#support", "40")
    page.click("#run")
    expect(page.locator("#status")).to_have_text("Complete")
    expect(page.locator("#decision")).to_have_text("25")


def test_cleanup_warning_with_storage_error(studio_page, monkeypatch, failing_cleanup):
    import sqlite3
    from playwright.sync_api import expect
    from brainhouse import Agent

    def fail_write(*args, **kwargs):
        raise sqlite3.OperationalError("synthetic-write-error")

    page = studio_page
    with monkeypatch.context() as patch:
        patch.setattr("brainhouse.session.TemporaryDirectory", failing_cleanup)
        patch.setattr(Agent, "learn", fail_write)
        page.click("#run")
        expect(page.locator("#status")).to_have_text("Storage error")
        expect(page.locator("#notice")).to_contain_text("Temporary files may remain")
        expect(page.locator("#partial")).to_contain_text("Save unconfirmed")
        with page.expect_download() as export:
            page.click("#save")
        recording = export.value.path()
        assert len(json.loads(recording.read_bytes())) == 10
        for marker in ("discard-me", "synthetic-write-error", "cleanup_failed"):
            assert (
                marker not in page.content() and marker.encode() not in recording.read_bytes()
            )
        with page.expect_response("**/reference") as response:
            page.click("#example")
        assert response.value.status == 500 and response.value.body() == b""
        expect(page.locator("#notice")).to_contain_text("Temporary files may remain")
        expect(page.locator("#decision")).to_have_text("12")
    page.set_input_files("#file", recording)
    expect(page.locator("#status")).to_have_text("Verified · partial")
    expect(page.locator("#notice")).not_to_contain_text("Temporary files may remain")


def test_partial_replay_does_not_repeat_failed_episode_write(studio_page, monkeypatch):
    from playwright.sync_api import expect

    from brainhouse import Agent

    attempts = []
    learn = Agent.learn

    def interrupt_second(agent, text, kind="fact", *, meta=None):
        if kind == "episode":
            attempts.append(agent.name)
            if agent.name == "servers":
                agent.brain.db.execute("""CREATE TRIGGER fail BEFORE INSERT ON nodes
                    BEGIN SELECT RAISE(ABORT,'discard-me'); END""")
        return learn(agent, text, kind, meta=meta)

    monkeypatch.setattr(Agent, "learn", interrupt_second)
    page = studio_page
    page.click("#run")
    expect(page.locator("#status")).to_have_text("Storage error")
    expect(page.locator("#notice")).to_contain_text("Export JSON")
    expect(page.locator("body")).not_to_contain_text("discard-me")
    expect(page.locator("#partial")).to_contain_text("Save unconfirmed")
    expect(page.locator("#decision")).to_have_text("12")
    assert attempts == ["support", "servers"]
    with page.expect_download() as event:
        page.click("#save")
    recording = event.value.path()
    assert b"discard-me" not in recording.read_bytes()
    page.reload()
    page.set_input_files("#file", recording)
    expect(page.locator("#status")).to_have_text("Verified · partial")
    expect(page.locator("#partial")).to_contain_text("Save unconfirmed")
    expect(page.locator("#decision")).to_have_text("12")
    expect(page.locator("#graph g")).to_have_count(6)
    assert attempts == ["support", "servers"]


def test_seed_rejection_before_task(studio_page, monkeypatch):
    from playwright.sync_api import expect
    from brainhouse.session import seed_memory

    def altered(brain, name, limit):
        labels = seed_memory(brain, name, limit)
        if name == "support":
            brain.add("unexpected note", "fact")
        return labels

    page = studio_page
    recording = Path(__file__).resolve().parents[1] / "docs" / "pilot-over-capacity.json"
    for previous in (False, True):
        if previous:
            page.set_input_files("#file", recording)
            expect(page.locator("#status")).to_have_text("Reconstructed")
            page.fill("#support", "40")
        with monkeypatch.context() as patch:
            patch.setattr("brainhouse.session.seed_memory", altered)
            with page.expect_response("**/run") as response:
                page.click("#run")
            expect(page.locator("#status")).to_have_text("Source mismatch")
            assert response.value.json() == {"stage": "error", "code": "sources"}
            expect(page.locator("#notice")).to_contain_text("No new timeline")
            if previous:
                expect(page.locator("#notice")).to_contain_text("previous timeline")
                expect(page.locator("#decision")).to_have_text("14")
                with page.expect_download() as export:
                    page.click("#save")
                assert json.loads(export.value.path().read_bytes()) == json.loads(
                    recording.read_bytes()
                )
            else:
                expect(page.locator("#save")).to_be_disabled()
                expect(page.locator("#notice")).not_to_contain_text("Export")
    page.click("#run")
    expect(page.locator("#status")).to_have_text("Complete")
    expect(page.locator("#decision")).to_have_text("25")


def test_changed_source_stops_stream_before_public_reply(studio_page, monkeypatch):
    from playwright.sync_api import expect
    from brainhouse import Agent

    page = studio_page
    ask = Agent.ask

    def change(agent, stage, task, *notes):
        reply = ask(agent, stage, task, *notes)
        if stage == "critique":
            agent.correct_fact(1, "Pilot capacity: 3")
            return "withdrawn reply"
        return reply

    with monkeypatch.context() as patch:
        patch.setattr(Agent, "ask", change)
        page.click("#run")
        expect(page.locator("#status")).to_have_text("Source mismatch")
        expect(page.locator("#notice")).to_contain_text("events received so far")
        expect(page.locator("#decision")).to_have_text("—")
        with page.expect_download() as export:
            page.click("#save")
        recording = export.value.path()
        frames = json.loads(recording.read_bytes())
        assert len(frames) == 5 and frames[-1]["stage"] == "propose"
        assert (
            "withdrawn reply" not in page.content()
            and b"withdrawn reply" not in recording.read_bytes()
        )
    page.set_input_files("#file", recording)
    expect(page.locator("#status")).to_have_text("Verified \u00b7 partial")
    page.click("#run")
    expect(page.locator("#status")).to_have_text("Complete")


def test_unverified_sources_keep_only_the_discussion(studio_page, monkeypatch):
    from playwright.sync_api import expect

    from brainhouse import Agent

    page = studio_page
    with monkeypatch.context() as patch:
        patch.setattr(Agent, "episode_sources", lambda *_: None)
        page.click("#run")
        expect(page.locator("#status")).to_have_text("Source mismatch")
        expect(page.locator("#notice")).to_contain_text("could not be verified")
        expect(page.locator("#partial")).to_contain_text("Save unconfirmed")
        expect(page.locator("#decision")).to_have_text("12")
        expect(page.locator("#graph g")).to_have_count(6)
        with page.expect_download() as event:
            page.click("#save")
        recording = event.value.path()
        frames = json.loads(recording.read_bytes())
        assert len(frames) == 10 and frames[-1]["stage"] == "synthesize"
    page.set_input_files("#file", recording)
    expect(page.locator("#status")).to_have_text("Verified · partial")


def test_decision_handoff_replay(endpoint):
    from playwright.sync_api import expect

    model = PilotModel("local", endpoint.origin, "fixture")
    endpoint.replies = ['{"count":999}'] * 7
    with open_studio(model) as page:
        page.fill("#support", "999")
        page.fill("#servers", "999")
        page.click("#run")
        status = page.locator("#status")
        expect(status).to_have_text("Complete")
        expect(page.locator("#feed")).to_contain_text("Both limits included")
        with page.expect_download() as export:
            page.click("#save")
        frames = json.loads(export.value.path().read_bytes())
        assert frames[9]["arbiter_measurements"] == {"support": 999, "servers": 999}
        posts = []
        page.on("request", lambda r: posts.append(r.post_data) if r.method == "POST" else None)

        def load(events):
            page.set_input_files(
                "#file",
                {
                    "name": "example.json",
                    "mimeType": "application/json",
                    "buffer": json.dumps(events).encode(),
                },
            )

        for length in (10, 11):
            load(frames[:length])
            expect(status).to_have_text(
                "Reconstructed" if length == 11 else "Reconstructed · partial"
            )
            expect(page.locator("#feed")).to_contain_text("Both limits included")
            assert json.loads(posts[-1])["handoff"] is True
        frames[9]["arbiter_measurements"]["servers"] = 998
        load(frames)
        expect(status).to_have_text("Import failed")
        assert len(posts) == 2
        del frames[9]["arbiter_measurements"]
        load(frames)
        expect(status).to_have_text("Reconstructed")
        expect(page.locator("#feed")).to_contain_text("Arbiter inputs not recorded")
        assert "handoff" not in json.loads(posts[-1])
        assert len(endpoint.calls) == 7


def test_cloud_confirmation_is_per_run_and_never_used_for_replay(monkeypatch):
    transport = Mock()
    monkeypatch.setattr("brainhouse.model.HTTPSConnection", transport)
    response = transport.return_value.getresponse.return_value
    response.status = 200
    response.headers.get_all.return_value = []
    response.read.return_value = json.dumps(
        {"choices": [{"message": {"content": '{"count":8}'}}]}
    ).encode()
    model = PilotModel("cloud", "https://example.invalid", "synthetic-provider")
    with open_studio(model) as page:
        from playwright.sync_api import expect

        status = page.locator("#status")
        dialogs = []
        posts = []

        def confirm(dialog):
            dialogs.append(dialog.message)
            if len(dialogs) == 2:
                dialog.accept()
            else:
                dialog.dismiss()

        def observe(request):
            if request.method == "POST":
                posts.append((request.url, request.headers.get("x-brainhouse-cloud")))

        page.on("dialog", confirm)
        page.on("request", observe)
        recording = Path(__file__).resolve().parents[1] / "docs" / "pilot-over-capacity.json"
        page.set_input_files("#file", recording)
        expect(status).to_have_text("Reconstructed")
        page.fill("#support", "0")
        page.click("#replay")
        expect(page.locator("#restore")).to_be_disabled()
        page.click("#stop")
        expect(status).to_have_text("Paused")
        page.click("#restore")
        expect(page.locator("#support")).to_have_value("12")
        expect(status).to_have_text("Paused")
        assert not dialogs
        assert posts == [(page.url + "reference", None)]
        page.fill("#support", "8")
        page.click("#run")
        assert len(dialogs) == 1 and "Support 8 · Servers 25" in dialogs[0]
        assert "charges" in dialogs[0]
        expect(status).to_have_text("Paused")
        expect(page.locator("#limits")).to_have_text("Support 12 · Servers 25")
        assert len(posts) == 1
        transport.assert_not_called()

        page.click("#run")
        expect(status).to_have_text("Complete")
        expect(page.locator("#limits")).to_have_text("Support 8 · Servers 25")
        expect(page.locator("#decision")).to_have_text("8")
        assert posts[1] == (page.url + "run/cloud", "confirmed")
        with page.expect_download() as event:
            page.click("#save")
        page.set_input_files("#file", event.value.path())
        expect(status).to_have_text("Reconstructed")
        expect(page.locator("#origin")).to_contain_text("JSON · Cloud model")
        assert len(dialogs) == 2
        page.locator("#servers").press("Enter")
        assert len(dialogs) == 3
        assert posts[2:] == [(page.url + "reference", None)]
        assert transport.call_count == transport.return_value.request.call_count == 7


def test_example_replays_public_counts_without_inference(monkeypatch):
    from playwright.sync_api import expect

    provider = Mock(side_effect=AssertionError("unexpected inference"))
    monkeypatch.setattr(PilotModel, "count", provider)
    model = PilotModel("cloud", "https://example.invalid", "synthetic-provider")
    with open_studio(model) as page:
        example = page.locator("#example")
        requests = []
        page.on("request", lambda r: requests.append((r.method, r.url)))
        page.fill("#support", "40")
        example.press("Enter")
        expect(page.locator("#status")).to_have_text("Replay")
        expect(page.locator("#mode")).to_contain_text("Cloud model")
        expect(page.locator("#origin")).to_have_text("Example · Recorded local model")
        expect(page.locator("#wording")).to_contain_text("The recording supplies")
        expect(page.locator("#notice")).to_contain_text("No model contacted")
        expect(example).to_be_disabled()
        expect(page.locator("#stop")).to_be_focused()
        page.keyboard.press("Space")
        expect(page.locator("#status")).to_have_text("Paused")
        expect(page.locator("#support")).to_have_value("40")
        expect(page.locator("#draft")).to_be_visible()
        expect(page.locator("#decision")).to_have_text("—")
        page.locator("#seek").press("End")
        expect(page.locator("#decision")).to_have_text("14")
        expect(page.locator("#capacity")).to_have_text("Exceeds measured capacity by 2.")
        expect(page.locator("#checks button")).to_have_count(2)
        with page.expect_download() as download:
            page.click("#save")
        source = Path(__file__).resolve().parents[1] / "docs" / "pilot-over-capacity.json"
        assert json.loads(download.value.path().read_bytes()) == json.loads(source.read_bytes())
        assert requests == [("POST", page.url + "reference")]
        provider.assert_not_called()


def test_example_failure_preserves_current_run(studio_page):
    from playwright.sync_api import expect

    page = studio_page
    page.fill("#support", "40")
    page.click("#run")
    expect(page.locator("#status")).to_have_text("Complete")
    page.route("**/reference", lambda route: route.fulfill(status=503))
    page.click("#example")
    expect(page.locator("#status")).to_have_text("Example unavailable")
    expect(page.locator("#decision")).to_have_text("25")
    expect(page.locator("#origin")).to_have_text("This session · Offline rules")
    expect(page.locator("#save")).to_be_enabled()
    expect(page.locator("#example")).to_be_enabled()
    expect(page.locator("#notice")).to_contain_text("Previous view preserved")
    source = Path(__file__).resolve().parents[1] / "docs" / "pilot-over-capacity.json"
    changed = json.loads(source.read_bytes())
    changed[9]["text"] = "Invite 12 users."
    page.route("**/reference", lambda route: route.fulfill(json=changed))
    page.click("#example")
    expect(page.locator("#status")).to_have_text("Example unavailable")
    with page.expect_download() as download:
        page.click("#save")
    kept = json.loads(download.value.path().read_bytes())
    assert kept[0]["limits"]["support"] == 40 and kept[0]["mode"] == "offline"


@pytest.mark.parametrize("secondary", [False, True])
def test_model_error_preserves_public_prefix(endpoint, monkeypatch, failing_cleanup, secondary):
    model = PilotModel("local", endpoint.origin, "synthetic-provider")
    endpoint.replies = ['{"count":15}', '{"count":25}', "invalid-test-output"]
    with open_studio(model) as page:
        from playwright.sync_api import expect

        status = page.locator("#status")
        with monkeypatch.context() as patch:
            if secondary:
                patch.setattr("brainhouse.session.TemporaryDirectory", failing_cleanup)
            page.click("#run")
            expect(status).to_have_text("Model error")
            assert ("Temporary files may remain" in page.inner_text("#notice")) == secondary
        expect(page.locator("#origin")).to_have_text("This session · Local model")
        expect(page.locator("#wording")).to_contain_text("The model supplies")
        expect(page.locator("#feed .model-count")).to_have_text(["15", "25"])
        expect(page.locator("#notice")).to_contain_text(
            "Review · Model returned an invalid count."
        )
        expect(page.locator("#partial")).to_be_visible()
        expect(page.locator("#feed .entry")).to_have_count(5)
        expect(page.locator("#decision")).to_have_text("—")
        gap = "First excess · Step 3 · Support proposal · 15 vs 12 (3 over)"
        expect(page.locator("#checks .excess")).to_have_text(gap)
        with page.expect_download() as event:
            page.click("#save")
        recording = event.value.path().read_bytes()
        for marker in ("invalid-test-output", "discard-me", model.model, endpoint.origin):
            assert marker not in page.content() and marker.encode() not in recording
        assert [e["stage"] for e in json.loads(recording)] == [
            "task",
            "recall",
            "propose",
            "recall",
            "propose",
        ]
        page.set_input_files("#file", event.value.path())
        expect(status).to_have_text("Reconstructed · partial")
        expect(page.locator("#checks .excess")).to_have_text(gap)
        expect(page.locator("#feed .entry")).to_have_count(5)
        expect(page.locator("#notice")).to_contain_text("No model contacted")
        assert len(endpoint.calls) == 3
        endpoint.replies = ['{"count":12}'] * 7
        page.click("#run")
        expect(status).to_have_text("Complete")
        expect(page.locator("#decision")).to_have_text("12")
        expect(page.locator("#checks .excess")).to_have_count(0)
        expect(page.locator("#checks button")).to_have_text(
            "Step 5 · Servers proposal · 12 vs 25 (13 below)"
        )
        expect(page.locator("#partial")).to_be_hidden()
        assert len(endpoint.calls) == 10


@pytest.mark.parametrize("fault", ["short", "conflict"])
def test_invalid_final_cannot_appear_in_replay(endpoint, fault):
    from playwright.sync_api import expect

    model = PilotModel("local", endpoint.origin, "synthetic-provider")
    endpoint.replies = ['{"count":12}'] * 6 + ['{"count":17}']

    def final_fault(call):
        if call != 7:
            return []
        if fault == "short":
            return [("Content-Length", "500")]
        endpoint.raw_reply = json.dumps(
            {
                "choices": [{"message": {"content": '{"count":17}'}}],
                "error": {"message": "discard-me"},
            }
        ).encode()
        return []

    endpoint.reply_headers = final_fault
    with open_studio(model) as page:
        page.click("#run")
        expect(page.locator("#status")).to_have_text("Model error")
        reason = "unavailable" if fault == "short" else "returned an invalid count"
        expect(page.locator("#notice")).to_contain_text(f"Decision · Model {reason}.")
        expect(page.locator("#decision")).to_have_text("—")
        with page.expect_download() as export:
            page.click("#save")
        recording = export.value.path()
        events = json.loads(recording.read_bytes())
        assert len(events) == 9 and events[-1]["stage"] == "revise"
        assert (
            "discard-me" not in page.content() and b"discard-me" not in recording.read_bytes()
        )
        page.set_input_files("#file", recording)
        expect(page.locator("#status")).to_have_text("Reconstructed · partial")
        expect(page.locator("#decision")).to_have_text("—")
        assert len(endpoint.calls) == 7


def test_stop_after_decision_reopens_without_save_confirmation(studio_page, monkeypatch):
    from playwright.sync_api import expect

    from brainhouse.studio import Handler

    # Widen only the final reading interval. The real HTTP disconnect must end it.
    publish = Handler.publish
    stopped = Event()

    def pause_after_decision(handler, event):
        if event["stage"] != "synthesize":
            return publish(handler, event)
        handler.server.interval = 4
        try:
            publish(handler, event)
        except ConnectionAbortedError:
            stopped.set()
            raise

    monkeypatch.setattr(Handler, "publish", pause_after_decision)
    page = studio_page
    page.click("#run")
    expect(page.locator("#decision")).to_have_text("12")
    page.click("#stop")
    expect(page.locator("#status")).to_have_text("Stopped")
    assert stopped.wait(3)
    expect(page.locator("#partial")).to_contain_text("Save unconfirmed")
    with page.expect_download() as event:
        page.click("#save")
    recording = event.value.path()
    log = json.loads(recording.read_bytes())
    assert len(log) == 10 and log[-1]["stage"] == "synthesize"
    assert all("episodes" not in frame for frame in log)
    page.reload()
    page.set_input_files("#file", recording)
    expect(page.locator("#status")).to_have_text("Verified · partial")
    expect(page.locator("#partial")).to_contain_text("Save unconfirmed")
    expect(page.locator("#decision")).to_have_text("12")
    for team in ("support", "servers"):
        page.select_option("#agent", team)
        expect(page.locator("#graph g")).to_have_count(6)
        expect(page.locator("#graph")).not_to_contain_text("Decision")


def test_navigate_similarity_links_in_memory(studio_page):
    from playwright.sync_api import expect

    page = studio_page
    page.set_viewport_size({"width": 320, "height": 680})
    page.click("#run")
    links = page.locator(".similarity button")
    expect(links).to_have_count(5)
    links.first.focus()
    expect(page.locator("#status")).to_have_text("Complete")
    expect(links.first).to_be_focused()
    graph = page.locator("#graph")
    graph.locator('[data-id="3"]').press("Enter")
    expect(links).to_have_text(["#2 · 0.882", "#4 · 0.808", "#1 · 0.447"])
    expect(links.last).to_have_css("border-top-style", "dashed")
    expect(links.last).to_have_accessible_name("#1 Capacity · Tentative similarity 0.447")
    links.first.hover()
    expect(graph.locator("line.preview")).to_have_count(1)
    expect(graph.locator("g.preview")).to_have_attribute("data-id", "2")
    page.mouse.move(0, 0)
    expect(graph.locator(".preview")).to_have_count(0)
    links.first.focus()
    page.keyboard.press("Tab")
    expect(graph.locator("g.preview")).to_have_attribute("data-id", "4")
    page.keyboard.press("Enter")
    expect(graph.locator(".chosen")).to_have_attribute("data-id", "4")
    expect(graph.locator(".chosen")).to_be_focused()
    expect(page.locator("#details")).to_contain_text("shift roster")
    expect(page.locator("#agent")).to_have_value("support")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")


def test_keyboard_run_and_replay_keep_controls_reachable(studio_page):
    from playwright.sync_api import expect

    page = studio_page
    page.set_viewport_size({"width": 320, "height": 640})
    run, stop, replay = (page.locator(selector) for selector in ("#run", "#stop", "#replay"))
    status = page.locator("#status")
    run.press("Enter")
    expect(status).to_have_text("Running")
    expect(stop).to_be_focused()
    page.keyboard.press("Space")
    expect(status).to_have_text("Stopped")
    expect(run).to_be_focused()

    recording = Path(__file__).resolve().parents[1] / "docs" / "pilot-over-capacity.json"
    page.set_input_files("#file", recording)
    expect(status).to_have_text("Reconstructed")
    page.locator("#graph g").last.press("Enter")
    expect(page.locator("#details")).to_contain_text("Council episode")
    replay.press("Enter")
    expect(replay).to_have_text("Pause")
    expect(replay).to_be_focused()
    expect(replay).to_be_in_viewport()
    expect(page.locator("#graph .chosen")).to_have_attribute("data-id", "1")
    page.keyboard.press("Space")
    expect(status).to_have_text("Paused")
    expect(replay).to_have_text("Resume")
    expect(replay).to_be_focused()
    page.keyboard.press("Enter")
    expect(status).to_have_text("Replay")
    stop.press("Enter")
    expect(replay).to_be_focused()
    expect(status).to_have_text("Paused")


def test_keyboard_graph_and_three_digit_limits_on_small_screens(studio_page):
    from playwright.sync_api import expect

    page = studio_page
    page.set_viewport_size({"width": 320, "height": 640})
    page.fill("#support", "999")
    page.fill("#servers", "888")
    page.click("#run")
    graph = page.get_by_role("group", name="support memory graph")
    expect(graph.get_by_role("button")).to_have_count(6)
    page.locator("#agent").focus()
    page.keyboard.press("Tab")
    page.keyboard.press("Tab")
    page.keyboard.press("Space")
    budget = graph.get_by_role("button", name="#2 Budget")
    expect(budget).to_have_attribute("aria-pressed", "true")
    expect(page.locator("#status")).to_have_text("Complete")
    expect(budget).to_be_focused()
    expect(budget).to_have_attribute("aria-describedby", "details")
    expect(page.locator("#details")).to_contain_text("Recalled")
    expect(page.locator("#support-vote")).to_have_text("999 → 888")
    expect(page.locator("#decision")).to_have_text("888")
    graph.get_by_role("button", name="Decision").press("Enter")
    page.keyboard.press("Tab")
    expect(page.locator("#details button").first).to_be_focused()
    page.keyboard.press("Enter")
    expect(page.locator("#graph .chosen")).to_be_focused()
    for width in (320, 360, 761):
        page.set_viewport_size({"width": width, "height": 640})
        assert page.locator("#graph .caption").first.bounding_box()["height"] >= 14
        assert page.evaluate("""() => ['html', '.votes', 'footer', '#feed'].every(selector => {
            const el = document.querySelector(selector);
            return el.scrollWidth <= el.clientWidth;
        })""")


def test_saved_copy_navigation_tracks_visible_receipts(studio_page):
    from playwright.sync_api import expect

    page = studio_page
    sample = Path(__file__).resolve().parents[1] / "docs" / "pilot-over-capacity.json"
    page.set_input_files("#file", sample)
    expect(page.locator("#status")).to_have_text("Reconstructed")
    copies = page.locator("#feed .entry:last-child button")
    expect(copies).to_have_text(["Support copy", "Servers copy"])
    details = page.locator("#details")
    for team, peer in (("Support", "Servers"), ("Servers", "Support")):
        copies.get_by_text(team + " copy", exact=True).press("Enter")
        expect(page.locator("#agent")).to_have_value(team.lower())
        expect(page.locator("#graph .chosen")).to_be_focused()
        expect(details).to_contain_text("Review from " + peer)
        expect(details).to_contain_text(team + " revision")
        details.get_by_role("button", name="Compare " + peer + " copy").click()
        expect(page.locator("#agent")).to_have_value(peer.lower())
        expect(details).to_contain_text("Review from " + team)
        expect(page.locator("#graph .trace")).to_have_count(5)
        details.locator("button").first.click()
        expect(details).to_contain_text("Recalled 1 of 5")
        details.get_by_role("button", name="View " + peer + " decision").press("Enter")
        expect(details).to_contain_text(peer + " revision")
    page.locator('#graph g[data-id="6"]').click()
    expect(details).to_contain_text("Not recalled")
    expect(details.get_by_role("button", name="View Support decision")).to_have_count(0)
    page.locator("#seek").press("ArrowLeft")
    expect(page.locator("#feed")).not_to_contain_text("Support copy")
    page.locator('#graph g[data-id="1"]').click()
    expect(details.get_by_role("button", name="View Support decision")).to_have_count(0)
    page.locator("#seek").press("End")
    expect(copies).to_have_count(2)
    with page.expect_download() as download:
        page.click("#save")
    assert json.loads(download.value.path().read_bytes()) == json.loads(sample.read_bytes())


def test_pilot_round_trip(studio_page):
    from playwright.sync_api import expect

    page = studio_page
    status = page.locator("#status")
    page.fill("#support", "38")
    page.click("#run")
    expect(status).to_have_text("Complete")
    expect(page.locator("#feed")).to_contain_text("Invite 25 users.")
    expect(page.locator("#feed")).to_contain_text("temporary memory. Export JSON to keep it.")
    expect(page.locator("#partial")).to_be_hidden()
    expect(page.locator("#support-vote")).to_have_text("38 \u2192 25")
    expect(page.locator("#decision")).to_have_text("25")
    expect(page.locator("#difference")).to_contain_text("gap of 13")
    page.fill("#servers", "999")
    expect(page.locator("#draft-note")).to_contain_text("Support 38 · Servers 25")
    expect(page.locator("#limits")).to_have_text("Support 38 · Servers 25")
    expect(page.locator("#origin")).to_have_text("This session · Offline rules")
    page.locator("#feed button", has_text="Servers 25").click()
    expect(page.locator("#agent")).to_have_value("servers")
    expect(page.locator("#details")).to_contain_text("Pilot capacity: 25")
    page.locator("#feed button").first.press("Enter")
    expect(page.locator("#agent")).to_have_value("support")
    expect(page.locator("#details")).to_contain_text("Staffing plan")
    expect(page.locator("#graph .chosen")).to_be_focused()
    page.select_option("#agent", "servers")
    page.locator("#graph g").last.press("Enter")
    expect(page.locator("#details")).to_contain_text("Council episode")
    expect(page.locator("#details")).to_contain_text("Review from Support")
    expect(page.locator("#details")).to_contain_text("Servers revision")
    expect(page.locator("#details")).not_to_contain_text("cap=")
    expect(page.locator("#graph .trace")).to_have_count(5)
    page.locator("#details button").first.click()
    expect(page.locator("#graph .trace")).to_have_count(0)
    expect(page.locator("#details")).to_contain_text("Load test")

    page.route("**/run", lambda route: route.fulfill(status=409))
    page.click("#run")
    expect(status).to_contain_text("Busy")
    expect(page.locator("#decision")).to_have_text("25")
    expect(page.locator("#save")).to_be_enabled()
    page.unroute("**/run")

    with page.expect_download() as event:
        page.click("#save")
    frames = json.loads(event.value.path().read_bytes())
    assert len(frames) == 11
    assert frames[0]["limits"] == {"support": 38, "servers": 25}
    page.reload()
    requests = []
    page.on("request", lambda r: requests.append((r.url.split("/")[-1], r.post_data)))

    def load(log):
        page.set_input_files(
            "#file",
            {
                "name": "pilot.json",
                "mimeType": "application/json",
                "buffer": json.dumps(log).encode(),
            },
        )

    load(frames)
    expect(status).to_have_text("Verified")
    expect(page.locator("#support")).to_have_value("38")
    expect(page.locator("#draft")).to_be_hidden()
    page.fill("#support", "")
    page.fill("#servers", "0")
    expect(page.locator("#draft")).to_be_visible()
    page.click("#restore")
    expect(page.locator("#support")).to_be_focused()
    expect(page.locator("#support")).to_have_value("38")
    expect(page.locator("#servers")).to_have_value("25")
    expect(page.locator("#draft")).to_be_hidden()
    page.locator("#feed button", has_text="Support 38").click()
    expect(page.locator("#details")).to_contain_text("Pilot capacity: 38")
    page.click("#replay")
    expect(page.locator("#feed .entry")).to_have_count(1)
    page.click("#stop")
    expect(status).to_have_text("Paused")
    page.fill("#servers", "0")
    load(frames[:4])
    expect(status).to_have_text("Verified · partial")
    expect(page.locator("#draft")).to_be_hidden()
    expect(page.locator("#servers")).to_have_value("25")
    expect(page.locator("#origin")).to_have_text("JSON · Offline rules")
    expect(page.locator("#partial")).to_be_visible()
    expect(page.locator("#feed .entry")).to_have_count(4)
    expect(page.locator("#decision")).to_have_text("\u2014")
    frames[1]["hits"][0]["id"] = 999
    frames[2]["text"] = "Unexpected content"
    load(frames)
    expect(status).to_have_text("Import failed")
    expect(page.locator("#feed .entry")).to_have_count(4)
    assert len(requests) == 3
    for (endpoint, body), length in zip(requests, (11, 4, 11), strict=True):
        assert endpoint == "reference"
        assert json.loads(body) == {"support": 38, "servers": 25, "length": length}

    page.set_viewport_size({"width": 360, "height": 760})
    page.click("#theme")
    expect(page.locator("html")).to_have_class("light")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.click("#run")
    # The previous partial import also has six nodes until the new stream starts.
    expect(page.locator("#origin")).to_have_text("This session · Offline rules")
    expect(status).to_have_text("Running")
    expect(page.locator("#graph g")).to_have_count(6)
    page.click("#stop")
    expect(status).to_have_text("Stopped")
    expect(page.locator("#partial")).to_be_visible()
    expect(page.locator("#origin")).to_have_text("This session · Offline rules")


def test_import_boundaries_preserve_the_verified_timeline(studio_page):
    from playwright.sync_api import expect

    from brainhouse.session import session

    page = studio_page
    frames = []
    session(40, 25, frames.append)
    data = json.dumps(frames).encode()
    limit = 256 * 1024
    posts = []
    page.on("request", lambda r: posts.append(r.post_data) if r.method == "POST" else None)

    def load(buffer):
        page.set_input_files(
            "#file", {"name": "pilot.json", "mimeType": "application/json", "buffer": buffer}
        )

    equivalent = data.replace(b'"id": 1,', b'"id": 100e-2,', 1)
    equivalent = equivalent.replace(b'"support": 40,', b'"support": 40.0,', 1)
    assert equivalent != data
    load((b"\xef\xbb\xbf" + equivalent).ljust(limit))
    expect(page.locator("#status")).to_have_text("Verified")
    expect(page.locator("#decision")).to_have_text("25")
    assert len(posts) == 1
    partial = json.dumps(frames[:2]).encode()
    score = json.dumps(frames[1]["hits"][0]["score"]).encode()
    marker = b'"score": ' + score
    assert marker in partial
    for invalid, notice in (
        (data.ljust(limit + 1), "256 KiB"),
        (data.decode().encode("utf-16"), "valid JSON"),
        (data.decode().encode("utf-32"), "valid JSON"),
        (data.replace(b"Pilot", b"Pi\xfflot", 1), "valid JSON"),
        (data.replace(b'"id": 1,', b'"id": NaN,', 1), "valid JSON"),
        (data.replace(b'"id": 1,', b'"id": 1000,', 1), "precision"),
        (data.replace(b'"schema": 1', b'"schema": 2', 1), "schema 1"),
        (data.replace(b'"schema": 1', b'"schema": 2, "schema": 1', 1), "duplicate"),
        (data.replace(b'"id": 1', b'"i\\u0064": 9, "id": 1', 1), "duplicate"),
        (data.replace(b'"id": 1,', b'"id": 1.0000000000000001,', 1), "precision"),
        (data.replace(b'"energy": 0.95', b'"energy": 0.95000000000000001', 1), "precision"),
        (partial.replace(marker, marker + b"0000000000000000001", 1), "precision"),
    ):
        assert invalid != data
        load(invalid)
        expect(page.locator("#status")).to_have_text("Import failed")
        expect(page.locator("#notice")).to_contain_text(notice)
        expect(page.locator("#decision")).to_have_text("25")
        expect(page.locator("#feed .entry")).to_have_count(11)
        assert len(posts) == 1
    # A different valid ID passes numeric checks but fails source reconstruction.
    frames[1]["hits"][0]["id"] = frames[1]["hits"][1]["id"]
    load(json.dumps(frames[:2]).encode())
    expect(page.locator("#notice")).to_contain_text("Events differ")
    expect(page.locator("#decision")).to_have_text("25")
    assert len(posts) == 2
    assert json.loads(posts[-1]) == {"support": 40, "servers": 25, "length": 2}
    with page.expect_download() as event:
        page.click("#save")
    assert json.loads(event.value.path().read_bytes()) == json.loads(data)


def test_recorded_model_import_without_provider(studio_page):
    from playwright.sync_api import expect

    from brainhouse.experiment import compare_arbiters
    from brainhouse.session import RecordedModel, session

    page = studio_page
    counts = [12, 25, 12, 25, 12, 12, 9]
    frames = []
    session(12, 25, frames.append, model=RecordedModel("cloud", counts))
    posted = []
    page.on("request", lambda r: posted.append((r.url.split("/")[-1], r.post_data)))
    for length in (2, 6, 11):
        page.set_input_files(
            "#file",
            {
                "name": "recording.json",
                "mimeType": "application/json",
                "buffer": json.dumps(frames[:length]).encode(),
            },
        )
        expect(page.locator("#feed .entry")).to_have_count(length)
        expect(page.locator("#origin")).to_have_text("JSON · Cloud model · Unverified origin")
        expect(page.locator("#wording")).to_contain_text("The recording supplies")
        visible = {2: 0, 6: 3, 11: 7}[length]
        expect(page.locator("#feed .model-count")).to_have_count(visible)
        assert page.locator("#feed .model-count").all_text_contents() == [
            str(value) for value in counts[:visible]
        ]
        expect(page.locator("#status")).to_have_text(
            "Reconstructed" if length == 11 else "Reconstructed · partial"
        )
    expect(page.locator("#feed")).to_contain_text("Invite 9 users.")
    expect(page.locator("#difference")).to_have_text(
        "Agents agreed on 12. The decision differs by 3."
    )
    expect(page.locator("#capacity")).to_have_text("3 unused.")
    expect(page.locator("#partial")).to_be_hidden()
    with page.expect_download() as download:
        page.click("#save")
    report = compare_arbiters(download.value.path())
    assert report["recorded_answer"] == 9 and report["model_requests"] == 0
    assert report["revisions"] == {"support": 12, "servers": 12}
    assert len(posted) == 3
    for (endpoint, data), n, length in zip(posted, (0, 3, 7), (2, 6, 11), strict=True):
        assert endpoint == "reference"
        assert json.loads(data) == dict(
            mode="cloud", counts=counts[:n], support=12, servers=25, length=length
        )


def test_private_recording_fields_are_rejected_before_reconstruction(
    studio_page, mistyped_recordings
):
    from playwright.sync_api import expect

    page = studio_page
    sample = Path(__file__).resolve().parents[1] / "docs" / "pilot-over-capacity.json"
    page.set_input_files("#file", sample)
    expect(page.locator("#status")).to_have_text("Reconstructed")
    requests = []
    page.on("request", lambda request: requests.append(request.method))
    marker = "synthetic-private-marker"
    invalid = list(mistyped_recordings)
    for length, path in (
        (1, (0, "limits")),
        (1, (0, "sources", "servers")),
        (2, (1, "hits", 0)),
        (3, (2,)),
        (4, (3, "memory", "support", "edges", 0)),
        (11, (10, "episodes")),
        (11, (10, "memory", "support", "nodes", -1)),
        (11, (10, "memory", "servers", "nodes", -1, "text")),
    ):
        frames = json.loads(sample.read_bytes())[:length]
        target = frames
        for key in path[:-1]:
            target = target[key]
        field = path[-1]
        if field == "text":
            episode = json.loads(target[field])
            episode["selected_receipt"] = marker
            target[field] = json.dumps(episode)
        else:
            target[field]["selected_receipt"] = marker
        invalid.append(json.dumps(frames).encode())
    for data in invalid:
        page.set_input_files(
            "#file",
            {
                "name": "private.json",
                "mimeType": "application/json",
                "buffer": data,
            },
        )
        expect(page.locator("#status")).to_have_text("Import failed")
        expect(page.locator("#notice")).to_contain_text("fields")
        expect(page.locator("body")).not_to_contain_text(marker)
        assert requests == []
        expect(page.locator("#decision")).to_have_text("14")
    with page.expect_download() as download:
        page.click("#save")
    assert json.loads(download.value.path().read_bytes()) == json.loads(sample.read_bytes())


def test_modified_decision_copies_preserve_verified_graph_and_export(studio_page):
    from playwright.sync_api import expect

    page = studio_page
    sample = Path(__file__).resolve().parents[1] / "docs" / "pilot-over-capacity.json"
    page.set_input_files("#file", sample)
    expect(page.locator("#status")).to_have_text("Reconstructed")
    page.select_option("#agent", "servers")
    page.locator("#graph g").last.press("Enter")
    details = page.locator("#details")
    expect(details).to_contain_text("Servers revision")
    verified = details.inner_text()
    posts = []
    page.on("request", lambda r: posts.append((r.url.split("/")[-1], r.post_data)))
    for team, field, value in (
        ("support", "critiques_received", ["servers: discard-me"]),
        ("servers", "my_final", "discard-me"),
    ):
        frames = json.loads(sample.read_bytes())
        node = frames[-1]["memory"][team]["nodes"][-1]
        assert node["kind"] == "episode"
        content = json.loads(node["text"])
        content[field] = value
        node["text"] = json.dumps(content)
        page.set_input_files(
            "#file",
            {
                "name": "edited.json",
                "mimeType": "application/json",
                "buffer": json.dumps(frames).encode(),
            },
        )
        expect(page.locator("#notice")).to_contain_text("Events differ")
        expect(page.locator("#status")).to_have_text("Import failed")
        assert details.inner_text() == verified
        expect(page.locator("#graph .trace")).to_have_count(5)
    assert len(posts) == 2
    for path, data in posts:
        assert path == "reference"
        assert json.loads(data) == dict(
            mode="local", counts=[12, 20, 14, 16, 14, 17, 14], support=12, servers=25, length=11
        )
    with page.expect_download() as download:
        page.click("#save")
    assert json.loads(download.value.path().read_bytes()) == json.loads(sample.read_bytes())


@pytest.mark.parametrize("mode", ["offline", "local", "cloud"])
def test_reopen_shorter_recordings_without_retaining_later_events(studio_page, mode):
    from playwright.sync_api import expect

    from brainhouse.session import RecordedModel, session

    page = studio_page
    if mode == "local":
        source = Path(__file__).resolve().parents[1] / "docs" / "pilot-over-capacity.json"
        frames = json.loads(source.read_bytes())
    else:
        model = RecordedModel(mode, [0, 999, 0, 999, 0, 0, 0]) if mode == "cloud" else None
        frames = []
        session(0, 999, frames.append, model=model)
        frames = json.loads(json.dumps(frames))
    requests = []
    page.on(
        "request",
        lambda r: (
            requests.append((r.url.split("/")[-1], json.loads(r.post_data)))
            if r.method == "POST"
            else None
        ),
    )
    status = "Verified" if mode == "offline" else "Reconstructed"
    for length in range(11, 0, -1):
        prefix = frames[:length]
        page.set_input_files(
            "#file",
            {
                "name": "pilot.json",
                "mimeType": "application/json",
                "buffer": json.dumps(prefix).encode(),
            },
        )
        expect(page.locator("#feed .entry")).to_have_count(length)
        label = status if length == 11 else status + " · partial"
        expect(page.locator("#status")).to_have_text(label)
        with page.expect_download() as download:
            page.click("#save")
        assert json.loads(download.value.path().read_bytes()) == prefix
        # Pace consecutive exports so Chromium sees individual user downloads.
        if length > 1:
            page.wait_for_timeout(250)
        expected = dict(frames[0]["limits"], length=length)
        if mode != "offline":
            n = sum(
                event["stage"] in ("propose", "critique", "revise", "synthesize")
                for event in prefix
            )
            counts = (
                [0, 999, 0, 999, 0, 0, 0] if mode == "cloud" else [12, 20, 14, 16, 14, 17, 14]
            )
            expected.update(mode=mode, counts=counts[:n])
        assert requests == [("reference", expected)]
        requests.clear()


def test_resume_from_seek_and_preserve_reading_position(studio_page):
    from playwright.sync_api import expect

    page = studio_page
    recording = Path(__file__).resolve().parents[1] / "docs" / "pilot-over-capacity.json"
    page.set_input_files("#file", recording)
    expect(page.locator("#status")).to_have_text("Reconstructed")
    posts = []
    page.on("request", lambda r: posts.append(r.method) if r.method == "POST" else None)
    for _ in range(4):
        page.locator("#seek").press("ArrowLeft")
    expect(page.locator("#count")).to_have_text("7 / 11")
    expect(page.locator("#seek")).to_have_attribute(
        "aria-valuetext", "7 of 11 · Review · servers"
    )
    expect(page.locator("#replay")).to_have_text("Resume")
    feed = page.locator("#feed")
    assert feed.evaluate("el => el.scrollTop > 0")
    feed.evaluate("el => el.scrollTop = 0")
    page.click("#replay")
    expect(page.locator("#stop")).to_have_text("Pause")
    expect(page.locator("#count")).to_have_text("8 / 11")
    page.click("#stop")
    expect(page.locator("#status")).to_have_text("Paused")
    assert feed.evaluate("el => el.scrollTop") == 0
    page.click("#replay")
    expect(page.locator("#count")).to_have_text("9 / 11")
    page.locator("#feed button").first.press("Enter")
    expect(page.locator("#status")).to_have_text("Replay ended")
    expect(page.locator("#graph .chosen")).to_be_focused()
    expect(page.locator("#decision")).to_have_text("14")
    expect(page.locator("#replay")).to_have_text("Replay")
    page.click("#replay")
    expect(page.locator("#count")).to_have_text("1 / 11")
    page.click("#stop")
    assert not posts


def test_trace_proposal_gap_and_first_local_excess(studio_page):
    from playwright.sync_api import expect

    page = studio_page
    recording = Path(__file__).resolve().parents[1] / "docs" / "pilot-over-capacity.json"
    page.set_input_files("#file", recording)
    expect(page.locator("#status")).to_have_text("Reconstructed")
    requests = []
    page.on("request", lambda r: requests.append(r.method))
    checks = page.locator("#checks button")
    proposal = "Step 5 · Servers proposal · 20 vs 25 (5 below)"
    review = "First excess · Step 6 · Support review · 14 vs 12 (2 over)"
    expect(checks).to_have_text([proposal, review])
    expect(page.locator("#checks .excess")).to_have_text(review)
    page.fill("#servers", "999")
    page.fill("#support", "0")
    page.set_viewport_size({"width": 320, "height": 700})
    for index, name, source, text in [
        (0, "servers", "Load test", "I propose 20"),
        (1, "support", "Staffing plan", "upper bound is 14"),
    ]:
        checks.nth(index).press("Enter")
        expect(page.locator("#agent")).to_have_value(name)
        expect(page.locator("#details")).to_contain_text(source)
        expect(page.locator("#graph .chosen")).to_have_attribute("data-id", "1")
        expect(page.locator("#feed .inspected")).to_contain_text(text)
        expect(page.locator("#count")).to_have_text("11 / 11")
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    seek = page.locator("#seek")
    seek.press("Home")
    for _ in range(3):
        seek.press("ArrowRight")
    expect(checks).to_have_count(0)
    seek.press("ArrowRight")
    expect(checks).to_have_text([proposal])
    seek.press("ArrowRight")
    expect(checks).to_have_text([proposal, review])
    seek.press("ArrowLeft")
    expect(checks).to_have_text([proposal])
    assert not requests


def test_replay_preserves_over_capacity_decision(studio_page):
    from playwright.sync_api import expect

    page = studio_page
    recording = Path(__file__).resolve().parents[1] / "docs" / "pilot-over-capacity.json"
    page.set_input_files("#file", recording)
    expect(page.locator("#status")).to_have_text("Reconstructed")
    expect(page.locator("#decision")).to_have_text("14")
    gap = "Revised positions differ by 3."
    check = page.locator("#revision-check")
    warning = "Gap 8 → 3 · Lower count 12 → 14 (2 over the limit of 12)."
    expect(check).to_have_text(warning)
    expect(check).to_have_class("warning")
    expect(page.locator("#difference")).to_have_text(gap + " Decision matches Support.")
    expect(page.locator("#capacity")).to_have_text("Exceeds measured capacity by 2.")
    expect(page.locator("#capacity")).to_have_class("warning")
    page.set_viewport_size({"width": 360, "height": 760})
    expect(page.locator("#mode")).to_be_visible()
    expect(page.locator("#origin")).to_be_visible()
    for team, peer, review, revision in (
        ("Support", "Servers", 16, 14),
        ("Servers", "Support", 14, 17),
    ):
        page.select_option("#agent", team.lower())
        page.locator("#graph g").last.press("Enter")
        details = page.locator("#details")
        expect(details).to_contain_text("Invite 14 users.")
        expect(details).to_contain_text(
            f"Review from {peer} · My recommended upper bound is {review}"
        )
        expect(details).to_contain_text(f"{team} revision · My revised position is {revision}")
        records = details.get_by_role("group", name="Recalled records in rank order")
        expect(records.locator("button")).to_have_text(["#1", "#2", "#3", "#4", "#5"])
        expect(details.get_by_role("button", name=f"Compare {peer} copy")).to_be_visible()
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.locator("#seek").press("ArrowLeft")
    expect(page.locator("#details")).not_to_contain_text("Review from")
    page.locator("#seek").press("End")
    page.locator("#feed button", has_text="Support 12").click()
    expect(page.locator("#details")).to_contain_text("Pilot capacity: 12")
    expect(page.locator("#details")).to_be_in_viewport()
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.locator("#seek").press("ArrowLeft")
    page.locator("#seek").press("ArrowLeft")
    expect(page.locator("#difference")).to_have_text(gap)
    expect(check).to_have_text(warning)
    expect(page.locator("#capacity")).to_be_empty()
    page.locator("#seek").press("ArrowLeft")
    expect(check).to_be_empty()
    expect(check).not_to_have_class("warning")
    expect(page.locator("#capacity")).not_to_have_class("warning")
    page.locator("#seek").press("Home")
    expect(page.locator("#feed button")).to_have_count(0)
    expect(page.locator("#difference")).to_contain_text("Waiting")
    page.locator("#seek").press("End")
    page.locator("#feed button", has_text="Servers 25").click()
    expect(page.locator("#details")).to_contain_text("Load test")
    expect(page.locator("#capacity")).to_have_class("warning")
    expect(page.locator("#difference")).to_have_text(gap + " Decision matches Support.")
    with page.expect_download() as event:
        page.click("#save")
    assert json.loads(event.value.path().read_bytes()) == json.loads(recording.read_bytes())


def test_decision_comparison_handles_zero_and_equal_revisions(studio_page):
    from playwright.sync_api import expect

    from brainhouse.session import RecordedModel, session

    page = studio_page
    for x, y, decision, comparison, capacity in [
        (4, 0, 0, "Revised positions differ by 4. Decision matches Servers.", ""),
        (
            4,
            2,
            1,
            "Revised positions differ by 2. Decision matches neither agent.",
            "Exceeds measured capacity by 1.",
        ),
        (2, 2, 2, "Both agents agreed on 2.", "Exceeds measured capacity by 2."),
    ]:
        frames = []
        session(4, 0, frames.append, model=RecordedModel("local", [4, 0, 4, 0, x, y, decision]))
        page.set_input_files(
            "#file",
            {
                "name": "pilot.json",
                "mimeType": "application/json",
                "buffer": json.dumps(frames).encode(),
            },
        )
        expect(page.locator("#difference")).to_have_text(comparison)
        expect(page.locator("#capacity")).to_have_text(capacity)
        expect(page.locator("#decision")).to_have_text(str(decision))
        checks = page.locator("#checks button")
        if y:
            expect(checks).to_have_text(
                [f"First excess · Step 9 · Servers revision · {y} vs 0 ({y} over)"]
            )
        else:
            expect(checks).to_have_count(0)


def test_recording_origin_survives_status_changes(studio_page):
    from playwright.sync_api import expect

    page = studio_page
    origin = page.locator("#origin")
    recording = Path(__file__).resolve().parents[1] / "docs" / "pilot-over-capacity.json"
    page.set_input_files("#file", recording)
    label = "JSON · Local model · Unverified origin"
    expect(origin).to_have_text(label)
    wording = page.locator("#wording")
    expect(wording).to_have_text(
        "The recording supplies the bold counts. Studio writes the sentences."
    )
    numbers = page.locator("#feed .model-count")
    expect(numbers).to_have_text(["12", "20", "14", "16", "14", "17", "14"])
    page.locator("#seek").press("Home")
    expect(numbers).to_have_count(0)
    page.locator("#seek").press("End")
    expect(page.locator("#mode")).to_have_text("Server · Offline rules")
    page.click("#replay")
    page.click("#stop")
    expect(page.locator("#status")).to_have_text("Paused")
    expect(origin).to_have_text(label)
    expect(page.locator("#partial")).to_be_hidden()
    page.set_input_files(
        "#file", {"name": "bad.json", "mimeType": "application/json", "buffer": b"[]"}
    )
    expect(page.locator("#status")).to_have_text("Import failed")
    expect(origin).to_have_text(label)
    page.fill("#support", "999")
    page.route("**/run", lambda route: route.fulfill(status=409))
    page.click("#run")
    expect(page.locator("#status")).to_contain_text("Busy")
    expect(origin).to_have_text(label)
    expect(page.locator("#limits")).to_have_text("Support 12 · Servers 25")
    expect(wording).to_be_visible()
    page.unroute("**/run")
    page.click("#run")
    expect(origin).to_have_text("This session · Offline rules")
    expect(wording).to_be_hidden()
    expect(numbers).to_have_count(0)
    expect(page.locator("#limits")).to_have_text("Support 999 · Servers 25")
    expect(page.locator("#status")).to_have_text("Complete")
    expect(page.locator("#decision")).to_have_text("25")


def test_missing_measurement_stops_before_request_and_keeps_prefix(endpoint, monkeypatch):
    from playwright.sync_api import expect
    from brainhouse import Agent

    model = PilotModel("local", endpoint.origin, "synthetic-provider")
    with open_studio(model) as page:
        with monkeypatch.context() as patch:
            patch.setattr(Agent, "recall", lambda *_args, **_kwargs: [])
            page.click("#run")
            expect(page.locator("#status")).to_have_text("Missing or ambiguous limit")
            expect(page.locator("#notice")).to_contain_text("one measured limit")
            expect(page.locator("#partial")).to_be_visible()
            expect(page.locator("#decision")).to_have_text("—")
            assert not endpoint.calls
            with page.expect_download() as event:
                page.click("#save")
            frames = json.loads(event.value.path().read_bytes())
            assert [e["stage"] for e in frames] == ["task", "recall"]
            assert frames[1]["hits"] == []
        endpoint.replies = ['{"count":12}'] * 7
        page.click("#run")
        expect(page.locator("#status")).to_have_text("Complete")
        assert len(endpoint.calls) == 7


def test_ambiguous_provider_choices_never_become_a_vote(endpoint):
    from playwright.sync_api import expect

    model = PilotModel("local", endpoint.origin, "synthetic-provider")
    endpoint.raw_reply = json.dumps(
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": json.dumps({"count": count}),
                        "reasoning_content": "fixture-only",
                    }
                }
                for count in (731, 946)
            ]
        }
    ).encode()
    with open_studio(model) as page:
        page.click("#run")
        expect(page.locator("#status")).to_have_text("Model error")
        expect(page.locator("#notice")).to_contain_text(
            "Proposal · Model returned an invalid count."
        )
        expect(page.locator("#support-vote")).to_have_text("—")
        expect(page.locator("#decision")).to_have_text("—")
        with page.expect_download() as event:
            page.click("#save")
        recording = event.value.path()
        frames = json.loads(recording.read_bytes())
        assert [frame["stage"] for frame in frames] == ["task", "recall"]
        assert b"fixture-only" not in recording.read_bytes()
        page.set_input_files("#file", recording)
        expect(page.locator("#status")).to_have_text("Reconstructed · partial")
        expect(page.locator("#support-vote")).to_have_text("—")
        assert len(endpoint.calls) == 1


def test_recall_rank_and_energy_follow_visible_agent_history(studio_page):
    from playwright.sync_api import expect

    page = studio_page
    recording = Path(__file__).resolve().parents[1] / "docs" / "pilot-over-capacity.json"
    page.set_input_files("#file", recording)
    expect(page.locator("#status")).to_have_text("Reconstructed")
    details = page.locator("#details small")
    seek = page.locator("#seek")
    seek.press("Home")
    expect(details).to_have_text("Staffing plan · Energy 0.95")
    seek.press("ArrowRight")
    expect(details).to_contain_text("Energy 0.95 → 1.05")
    expect(details).to_contain_text("Recalled 1 of 5 · Score 0.338")
    page.select_option("#agent", "servers")
    expect(details).to_have_text("Load test · Energy 0.95")
    seek.press("ArrowRight")
    expect(details).to_have_text("Load test · Energy 0.95")
    seek.press("ArrowRight")
    page.locator('#graph g[data-id="5"]').click()
    expect(details).to_contain_text("Energy 0.95 → 1.05")
    expect(details).to_contain_text("Recalled 5 of 5 · Score 0.152")
    page.locator('#graph g[data-id="6"]').click()
    expect(details).to_contain_text("Energy 0.95 · Not recalled")
    seek.press("ArrowLeft")
    expect(details).not_to_contain_text("Not recalled")
    seek.press("End")
    page.locator('#graph g[data-id="7"]').click()
    expect(details).to_have_text("Council episode · Energy 1.00")
    page.click("#run")
    expect(page.locator("#status")).to_have_text("Complete")
    page.locator('#graph g[data-id="1"]').click()
    expect(details).to_contain_text("Energy 0.95 → 1.05")
    expect(details).to_contain_text("Recalled 1 of 5")


def test_studio_excess_steps_match_offline_inspection(studio_page, tmp_path):
    from playwright.sync_api import expect

    from brainhouse.experiment import compare_arbiters
    from brainhouse.session import RecordedModel, session

    page = studio_page
    recording = tmp_path / "pilot.json"
    for servers, counts, expected_first in (
        (0, [5, 2, 4, 0, 4, 0, 0], 3),
        (0, [4, 2, 4, 0, 4, 0, 0], 5),
        (0, [4, 0, 4, 0, 4, 0, 1], None),
        (0, [3, 0, 4, 1, 4, 0, 0], 7),
        (0, [4, 0, 4, 0, 5, 1, 999], 8),
        (0, [4, 0, 4, 0, 4, 1, 0], 9),
        (4, [4, 4, 5, 4, 4, 4, 3], 6),
        (4, [4, 4, 4, 4, 2, 2, 4], None),
        (4, [2, 4, 4, 4, 4, 4, 4], None),
        (4, [4, 4, 4, 4, 5, 5, 4], 8),
    ):
        events = []
        session(4, servers, events.append, model=RecordedModel("local", counts))
        recording.write_text(json.dumps(events), encoding="utf8")
        report = compare_arbiters(recording)
        page.set_input_files("#file", recording)
        expect(page.locator("#feed .model-count")).to_have_text([str(n) for n in counts])
        positions = report["recorded_positions"]
        before, after = positions["capacity_delta_before"], positions["capacity_delta_after"]
        check = page.locator("#revision-check")
        if before or after:
            limit = report["expected"]
            label = "at" if not after else f"{abs(after)} {'over' if after > 0 else 'below'}"
            expect(check).to_have_text(
                f"Gap {positions['gap_before']} → {positions['gap_after']} · "
                f"Lower count {limit + before} → {limit + after} ({label} the limit of {limit})."
            )
        else:
            expect(check).to_be_empty()
        assert check.evaluate("el => el.classList.contains('warning')") == (after > 0)
        first = report["first_team_excess_step"]
        assert first == expected_first
        marked = page.locator("#checks .excess")
        expect(marked).to_have_count(int(first is not None))
        if first is not None:
            expect(marked).to_contain_text(f"First excess · Step {first} ·")
        rows = [
            e
            for e in report["recorded_trace"]
            if e["step"] == first or (e["stage"] == "propose" and e["delta"])
        ]
        checks = page.locator("#checks button")
        expect(checks).to_have_count(len(rows))
        for i, row in enumerate(rows):
            button = checks.nth(i)
            expect(button).to_contain_text(f"Step {row['step']} ·")
            button.click()
            expect(page.locator("#agent")).to_have_value(row["actor"])
            expect(page.locator("#details")).to_contain_text(f"Pilot capacity: {row['limit']}")
            inspected = page.locator(f"#feed .entry.inspected:nth-child({row['step']})")
            expect(inspected.locator(".model-count")).to_have_text(str(row["count"]))
        delta = report["recorded_capacity_delta"]
        assert delta == counts[-1] - min(4, servers)
        message = f"{-delta} unused." if delta < 0 else ""
        if delta > 0:
            message = f"Exceeds measured capacity by {delta}."
        expect(page.locator("#capacity")).to_have_text(message)
