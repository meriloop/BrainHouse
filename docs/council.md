# Council protocol

A council is a synchronous call. Each responder accepts two positional strings, `stage` and `prompt`, and returns a string. You decide whether those strings ever leave the process.

The following example uses a fixed reply for each stage. Replace the callbacks with your own model adapter to generate replies. Give each agent a separate session if your adapter keeps conversation history.

```python
from tempfile import TemporaryDirectory
from brainhouse import Agent, House, run_council


def scripted(proposal, review, revision):
    def reply(stage, prompt):
        return {"propose": proposal, "critique": review, "revise": revision}[stage]
    return reply


with TemporaryDirectory() as root:
    house = House(root)
    plan = scripted("Launch today.", "A delay costs feedback.", "Invite ten users.")
    audit = scripted("Wait.", "We need a rollback plan.", "Start with a pilot.")
    with (
        Agent(house.apartment("alice"), "Plan releases.", respond=plan) as alice,
        Agent(house.apartment("bob"), "Review risks.", respond=audit) as bob,
    ):
        result = run_council(
            "How should we launch?",
            [alice, bob],
            arbitrate=lambda stage, prompt: "Try a ten-user pilot.",
        )
        assert result["critiques"]["alice"] == ["bob: We need a rollback plan."]
        print(result["synthesis"])
```

## Data flow

- BrainHouse collects every proposal before circulating any of them. A callback with shared state can defeat that separation.
- Critiques are addressed to individual authors. The arbiter sees the final positions as JSON. It receives an instruction to preserve dissent. The library cannot guarantee that a model follows the instruction.
- The caller receives `proposals`, `critiques`, `finals`, and `synthesis`. Each agent records the task, its own revision, incoming critiques and the common synthesis. Future recall can include these episodes.
- An agent runs all registered skills on the task during proposal generation. Register trusted functions only. Their output goes to that agent’s responder and may reach the other participants through the proposal.

## Cost and failures

For n agents the round makes n proposals, n × (n − 1) critiques, n revisions and one synthesis. Work grows quadratically. The library does not retry calls. A failed responder stops the round and propagates its exception. Side effects such as skill calls and recall updates can remain. Final episode writes commit independently across SQLite files.
