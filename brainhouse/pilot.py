"""Offline pilot sizing using facts read from two separate SQLite databases.

Run from the repository root with python -m brainhouse.pilot.
The callbacks accept controlled inputs from this example only.
"""

import json
import re
from tempfile import TemporaryDirectory

from . import Agent, House, run_council
from ._cli import CommandParser, storage_errors


class MissingCapacity(ValueError):
    """The proposal did not receive exactly one numeric measurement."""


class Reviewer:
    """Keep each responder's capacity private until its first proposal."""

    def __init__(self):
        self.limit = None

    def __call__(self, stage: str, prompt: str) -> str:
        if stage == "propose":
            self.limit = None
            readings = re.findall(r"^Pilot capacity: (\d+)$", prompt, re.MULTILINE)
            if not readings:
                raise MissingCapacity("Missing capacity measurement")
            if len(readings) != 1:
                raise MissingCapacity("Ambiguous capacity measurement")
            self.limit = int(readings[0])
            return f"cap={self.limit}"
        if stage == "critique":
            if self.limit is None:
                raise ValueError("No measurement yet")
            return f"My team can support cap={self.limit}."
        if stage == "revise":
            caps = [int(n) for n in re.findall(r"cap=(\d+)", prompt)]
            return f"cap={min(caps)}"
        raise ValueError(stage)


def decide(stage: str, prompt: str) -> str:
    positions = json.loads(prompt.splitlines()[-1])
    caps = [int(value.removeprefix("cap=")) for value in positions.values()]
    return f"Invite {min(caps)} users."


def pilot(support: int, servers: int) -> dict:
    if min(support, servers) < 0:
        raise ValueError("Capacity cannot be negative")
    with TemporaryDirectory() as root:
        house = House(root)
        with (
            Agent(house.apartment("support"), respond=Reviewer()) as team,
            Agent(house.apartment("servers"), respond=Reviewer()) as infra,
        ):
            team.learn(f"Pilot capacity: {support}")
            infra.learn(f"Pilot capacity: {servers}")
            return run_council("Pilot capacity", [team, infra], arbitrate=decide)


if __name__ == "__main__":
    CommandParser("brainhouse.pilot", __doc__).parse_args()
    with storage_errors():
        for seats in (12, 40):
            result = pilot(support=seats, servers=25)
            print(f"Support {seats} / Servers 25 -> {result['synthesis']}")
