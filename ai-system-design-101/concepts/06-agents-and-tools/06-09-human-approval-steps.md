# 6.9 Human approval steps

How to make an agent stop and ask a person before an action that matters.

[DIAGRAM: an agent loop that runs read actions freely, pauses on a write action, saves its state, shows the exact action to a person with approve and reject buttons, and then resumes or changes course based on the answer.]

Reading data is usually safe to let an agent do on its own, but sending an email, issuing a refund or deleting a record can't be taken back, so a person should see it first.

Decide this in code, not in the prompt, by marking each tool as one that runs freely or one that needs approval, because a model can be talked out of an instruction in its prompt.

When the agent calls a tool that needs approval, your code pauses the run, saves the state, and shows the person the exact action with its real values, for example refund $40 on order 1182, not a summary written by the model.

If the person approves, the tool runs and the loop continues, and if they reject it, the rejection and the reason go back to the model as the tool result so it can choose another step.

Too many approval requests teach people to click approve without reading, so ask only for actions that are risky, expensive or hard to undo.

## What breaks in production

- an approval screen that shows the model's description of the action instead of the parameters that will run
- a run that waits for approval in memory and is lost when the server restarts
- approvals for every small step, so people approve everything without reading

## Try it

List every tool your agent can call, mark each one as read, reversible write or irreversible write, and put an approval step in front of every irreversible one.

---

Part 1: Concepts > Agents and tools | Last checked: December 2026

Previous: [6.8 Agent skills: packaged instructions an agent loads when needed](./06-08-agent-skills-packaged-instructions-an-agent-loads-when-needed.md) | Next: [6.10 Loop limits and agent cost](./06-10-loop-limits-and-agent-cost.md)

Related: [8.7 Agent permissions and sandboxing](../08-guardrails-and-security/08-07-agent-permissions-and-sandboxing.md), [6.12 Background agents that run without you watching](./06-12-background-agents-that-run-without-you-watching.md), [6.6 Agent memory and state](./06-06-agent-memory-and-state.md)

Go deeper: [Human in the loop](https://www.masterdexter.io/learn/agents-and-tool-use/human-in-the-loop)
