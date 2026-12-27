"""The observer sees outputs and scoped references, never raw model inputs."""

import json

import pytest

from brainhouse import Agent, House, run_council


def test_event_order_and_sources(tmp_path):
    house = House(tmp_path)
    events = []

    def respond(stage, prompt):
        return stage.upper()

    with (
        Agent(house.apartment("east"), "private persona", respond=respond) as east,
        Agent(house.apartment("west"), respond=respond) as west,
    ):
        source = east.learn("pilot capacity internal measurement")
        result = run_council(
            "pilot capacity", [east, west], arbitrate=respond, observe=events.append
        )
        assert [e["seq"] for e in events] == list(range(1, 12))
        assert [e["stage"] for e in events] == [
            "task",
            "recall",
            "propose",
            "recall",
            "propose",
            "critique",
            "critique",
            "revise",
            "revise",
            "synthesize",
            "saved",
        ]
        assert events[1]["hits"][0]["id"] == source
        assert events[3]["hits"] == []
        assert events[5]["agent"] == "east" and events[5]["target"] == "west"
        assert events[-2]["text"] == result["synthesis"]
        assert events[-1]["episodes"] == {"east": 2, "west": 1}
        assert "private persona" not in json.dumps(events)
        assert "internal measurement" not in json.dumps(events)
        assert east.brain.db.execute("SELECT energy FROM nodes WHERE id=1").fetchone() == (1.1,)


def test_stop_before_inference(tmp_path):
    house = House(tmp_path)

    def stop(event):
        if event["stage"] == "recall":
            raise InterruptedError

    def unexpected(*args):
        pytest.fail("inference after stop")

    with (
        Agent(house.apartment("east"), respond=unexpected) as east,
        Agent(house.apartment("west"), respond=unexpected) as west,
    ):
        with pytest.raises(InterruptedError):
            run_council("pilot", [east, west], arbitrate=unexpected, observe=stop)
        assert all(a.brain.stats()["nodes"] == 0 for a in (east, west))
