# 6.3 Designing a tool

What a good tool looks like to the model that has to choose it and call it.

[DIAGRAM: one tool card with its name, description, input schema and output, with arrows showing the model reading the description to choose the tool and the schema to fill its inputs.]

The model only sees a tool's name, its description and its input schema, so those 3 things decide whether it picks the right tool and fills the inputs correctly.

Write the description the way you would explain the tool to a new team member, what it does, when to use it, when not to use it, and what each input means.

Give each tool one clear job, because 2 tools with overlapping descriptions make the model guess between them.

Keep inputs simple and typed, with enums where the values are fixed, so the model can't invent an option your code doesn't handle.

Return only what the model needs for the next step, for example the 5 fields of an order instead of the full database row, because every tool result goes into the context.

When the tool fails, return a message that says what went wrong and what to try instead, so the model can recover.

Validate every input in your code as well, because the model can still send a value that matches the schema but makes no sense.

## What breaks in production

- 2 tools with almost the same description, so the model calls a different one for the same question
- a tool that returns raw HTML or a full API response, so the context fills with data nobody needs
- a delete tool with no limit on what it can delete and no approval step

## Try it

Give your tool definitions, without the code, to a colleague, ask which tool they would call for 5 real requests, and fix every description they misread.

---

Part 1: Concepts > Agents and tools | Last checked: December 2026

Previous: [6.2 Agent loop: think, act, observe](./06-02-agent-loop-think-act-observe.md) | Next: [6.4 MCP: connecting tools to any model](./06-04-mcp-connecting-tools-to-any-model.md)

Related: [3.5 Function calling](../03-prompts-and-structured-output/03-05-function-calling.md), [12.4 Tool registry and sandbox](../12-design-patterns/12-04-tool-registry-and-sandbox.md), [6.11 When a tool fails: retries and recovery](./06-11-when-a-tool-fails-retries-and-recovery.md)

Go deeper: [Tool design](https://www.masterdexter.io/learn/agents-and-tool-use/tool-design)
