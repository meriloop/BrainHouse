"""Run the offline example with python -m brainhouse."""

from tempfile import TemporaryDirectory
from . import Agent, House, run_council
from ._cli import CommandParser, storage_errors


def demo():
    with TemporaryDirectory() as root:
        house = House(root)
        with Agent(house.apartment("alice")) as alice, Agent(house.apartment("bob")) as bob:
            alice.learn("Kestrel launches on Tuesday.")
            bob.learn("Merlin launches on Friday.")

        print("After reopening both databases")

        def planner(stage, prompt):
            return {
                "propose": "Ship on Tuesday.",
                "critique": "A full delay blocks feedback.",
                "revise": "Limit Tuesday to a pilot.",
            }[stage]

        def reviewer(stage, prompt):
            return {
                "propose": "Wait until Friday.",
                "critique": "Test rollback before a full launch.",
                "revise": "Keep the full release on Friday.",
            }[stage]

        with (
            Agent(house.apartment("alice"), respond=planner) as alice,
            Agent(house.apartment("bob"), respond=reviewer) as bob,
        ):
            print("Query      Alice   Bob")
            for query in ("Kestrel", "Merlin"):
                values = ["hit" if a.recall(query) else "-" for a in (alice, bob)]
                print(f"{query:<11}{values[0]:<8}{values[1]}")
            print("\nCouncil / scripted responses")
            result = run_council(
                "When should we launch?",
                [alice, bob],
                arbitrate=lambda stage, prompt: "Pilot Tuesday. Full release Friday.",
            )
            for name, text in result["finals"].items():
                print(f"{name}: {text}")
            print("decision:", result["synthesis"])


if __name__ == "__main__":
    CommandParser("brainhouse", __doc__).parse_args()
    with storage_errors():
        demo()
