# 6.6 Agent memory and state

What an agent keeps during one task, and what it keeps between tasks.

[DIAGRAM: one agent run saving its state (messages, tool results, plan, current step) to a store that survives a crash, and a separate long-term memory store that is read at the start of a run and written at the end.]

State is everything the agent needs to continue the current task, the messages so far, the tool results, the plan and which step it is on.

If state lives only in the memory of one process, a crash or a deploy in the middle of a long run loses the work, so save state after each step to a database and resume from the last saved step.

Memory is what the agent keeps between tasks, like a user's preferences, facts it learned about a project, or what worked last time.

Memory lives outside the model in a store you control, and your code decides what to write, when to retrieve it and how much of it goes into the context.

So the hard part isn't storing memory, it is deciding what is worth remembering, updating facts that changed, and deleting what turned out to be wrong.

Keep memory scoped to the right user or project, because one user's memory showing up in another user's run is a data leak.

## What breaks in production

- a run that restarts from step 1 after a timeout and sends the same email twice
- an old preference saved in memory that overrides what the user just said
- memory that grows with every run until retrieval brings back mostly noise

## Try it

Stop your agent in the middle of a real run and check whether it resumes from where it stopped without repeating a write action.

---

Part 1: Concepts > Agents and tools | Last checked: December 2026

Previous: [6.5 Planning patterns: ReAct and plan-and-execute](./06-05-planning-patterns-react-and-plan-and-execute.md) | Next: [6.7 Multi-agent systems: planner, workers and reviewer](./06-07-multi-agent-systems-planner-workers-and-reviewer.md)

Related: [C10 Agent memory vs RAG](../../which-one-to-choose/10-agent-memory-vs-rag.md), [4.4 Short-term and long-term memory](../04-context-and-memory/04-04-short-term-and-long-term-memory.md), [13.8 Design long-term memory for an assistant](../13-interview-corner/13-08-design-long-term-memory-for-an-assistant.md)

Go deeper: [Agent memory](https://www.masterdexter.io/learn/agents-and-tool-use/agent-memory)
