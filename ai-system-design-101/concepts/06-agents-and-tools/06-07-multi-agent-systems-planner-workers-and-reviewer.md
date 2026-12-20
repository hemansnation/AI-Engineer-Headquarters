# 6.7 Multi-agent systems: planner, workers and reviewer

When splitting a task across several agents helps, and what it costs you.

[DIAGRAM: a planner agent splitting one task into 3 subtasks, 3 worker agents each with its own context and tools running in parallel, and a reviewer agent checking the combined result before it goes back to the user.]

In a multi-agent system, each agent has its own instructions, its own tools and its own context window, and one agent coordinates the others.

A common shape is a planner that splits the task, workers that each handle one part, and a reviewer that checks the result before it goes out.

This helps when the parts are independent and can run in parallel, like researching 5 companies at the same time, or when one context window can't hold everything a single agent would need.

But every hand-off between agents is a place where context gets lost, because a worker only knows what the planner wrote in its task description.

You also pay for every agent's model calls, so a multi-agent run often uses many more tokens than a single agent on the same task.

Start with one agent and good tools, and split it only when you can show where the single agent fails.

## What breaks in production

- 2 workers doing the same search because the planner's task descriptions overlapped
- a worker that returns a long report, which fills the planner's context
- a reviewer with the same model and prompt as the worker, so it approves the same mistakes

## Try it

Before adding a second agent, run your single agent on 10 real tasks and write down exactly which failure the second agent would fix.

---

Part 1: Concepts > Agents and tools | Last checked: December 2026

Previous: [6.6 Agent memory and state](./06-06-agent-memory-and-state.md) | Next: [6.8 Agent skills: packaged instructions an agent loads when needed](./06-08-agent-skills-packaged-instructions-an-agent-loads-when-needed.md)

Related: [C5 Single agent vs multi-agent](../../which-one-to-choose/05-single-agent-vs-multi-agent.md), [P1 How Anthropic built a multi-agent research system](../../inside-real-ai-products/01-how-anthropic-built-a-multi-agent-research-system.md), [6.5 Planning patterns: ReAct and plan-and-execute](./06-05-planning-patterns-react-and-plan-and-execute.md)

Go deeper: [Multi-agent systems](https://www.masterdexter.io/learn/agents-and-tool-use/multi-agent-systems)
