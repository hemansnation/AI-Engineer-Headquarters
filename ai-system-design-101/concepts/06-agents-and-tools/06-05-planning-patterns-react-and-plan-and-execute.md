# 6.5 Planning patterns: ReAct and plan-and-execute

2 ways an agent can decide what to do next, one step at a time or with a plan first.

[DIAGRAM: on the left, ReAct as a loop of reason, act and observe repeating one step at a time, and on the right, plan-and-execute as a planner writing a numbered list, an executor running each step, and an arrow back to the planner when a step fails.]

In ReAct, the model reasons about the current situation, calls one tool, reads the result, and only then decides the next step.

This adapts well when each result changes what you should do next, like debugging, where the error message tells you which file to open.

But it only looks one step ahead, so on a long task it can wander, repeat itself or lose the original goal.

In plan-and-execute, the model first writes a plan as a list of steps, then an executor runs the steps one by one, often with a smaller model or plain code for each step.

This makes a run easier to follow and to check, because you can show or approve the plan before anything happens, and it can cost less.

But a plan written before seeing any results can be wrong, so you need a replan step when a result doesn't match what the plan expected.

You can also mix the two, with a short plan at the start and ReAct inside each step.

## What breaks in production

- a ReAct agent on a long task that loses track of the goal halfway through
- a plan that is never revised after step 2 fails, so every later step works on wrong data
- a plan with steps too vague to execute, like research the topic

## Try it

Ask your agent to write its plan before acting on 5 real tasks, and compare each plan with the steps it took.

---

Part 1: Concepts > Agents and tools | Last checked: December 2026

Previous: [6.4 MCP: connecting tools to any model](./06-04-mcp-connecting-tools-to-any-model.md) | Next: [6.6 Agent memory and state](./06-06-agent-memory-and-state.md)

Related: [6.2 Agent loop: think, act, observe](./06-02-agent-loop-think-act-observe.md), [6.7 Multi-agent systems: planner, workers and reviewer](./06-07-multi-agent-systems-planner-workers-and-reviewer.md), [U14 How a deep research agent plans, searches and writes](../../under-the-hood/14-how-a-deep-research-agent-plans-searches-and-writes.md)

Go deeper: [Planning patterns](https://www.masterdexter.io/learn/agents-and-tool-use/planning-patterns)
