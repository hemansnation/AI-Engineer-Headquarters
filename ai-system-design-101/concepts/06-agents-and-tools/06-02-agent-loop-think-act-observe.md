# 6.2 Agent loop: think, act, observe

How an agent runs, one model call at a time, until it finishes or something stops it.

[DIAGRAM: a circle of 3 steps (the model reads the context and picks an action, your code runs the tool, the result is added to the context), with one exit arrow to the final answer and a second exit for the step limit.]

An agent is a loop in your code around a model call.

On each turn, you send the model the task, the tool definitions and everything that happened so far, and it returns either a tool call or a final answer.

If it returns a tool call, your code runs the tool, adds the result to the message history and calls the model again, so the model observes what happened before it decides the next step.

The model never runs anything itself, it only asks, and your code decides whether the call runs and how.

The loop ends when the model returns an answer without a tool call, or when your code stops it because of a limit on steps, time or cost.

Because the whole history goes back to the model on every turn, a long run gets slower and more expensive with each step, and old tool results can bury the instructions that matter.

## What breaks in production

- a large tool result, like a full web page, added on step 2, so every later step pays for it again
- no step limit, so a confused model repeats the same tool call until someone notices
- a tool error raised as an exception that kills the loop, instead of going back to the model as a result

## Try it

Log the message history at every step of one real run, and check how many tokens each step sends and which tool results take up most of them.

---

Part 1: Concepts > Agents and tools | Last checked: December 2026

Previous: [6.1 Agent: an LLM that decides its own next step](./06-01-agent-an-llm-that-decides-its-own-next-step.md) | Next: [6.3 Designing a tool](./06-03-designing-a-tool.md)

Related: [U7 How function calling works under the hood](../../under-the-hood/07-how-function-calling-works-under-the-hood.md), [6.5 Planning patterns: ReAct and plan-and-execute](./06-05-planning-patterns-react-and-plan-and-execute.md), [6.10 Loop limits and agent cost](./06-10-loop-limits-and-agent-cost.md)

Go deeper: [Agents and tool use](https://www.masterdexter.io/learn/agents-and-tool-use)
