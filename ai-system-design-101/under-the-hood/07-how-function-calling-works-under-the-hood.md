# U7 How function calling works under the hood

How a model asks your code to run a function, and who runs it.

[DIAGRAM: your app sending tool definitions and a user message to the model, the model returning a tool call with JSON arguments, your code running the function, and the result going back to the model for the final answer.]

You are following one request where the model needs data it doesn't have, for example the status of an order.

## Step by step

1. your app sends the user message plus a list of tools, each with a name, a description and a JSON Schema for its arguments
2. the provider places these definitions in the model's context in a format the model was trained on
3. the model decides whether to answer or call a tool, and if it calls one, it generates the tool name and arguments as structured output
4. the API returns that tool call instead of a final answer, with a stop reason that says so
5. your code validates the arguments and runs the function, because the model never executes anything
6. you send the result back as a tool result linked to that call's ID
7. the model reads the result and either calls another tool or writes the answer

## Why it matters

The model only proposes a call and your code decides whether to run it, so permission checks, input validation and timeouts belong in your code.

Tool definitions are tokens in every request, so a long list of tools adds cost and makes it harder for the model to pick the right one.

## What breaks in production

- a vague tool description, so the model calls `search_orders` when it needed `get_order`
- arguments that look valid but are wrong, like a made-up order ID that your code runs without checking
- a tool error returned as an empty result, so the model tells the user nothing was found

---

Part 2: Under the hood | Last checked: December 2026

Previous: [U6 How reasoning models spend extra time thinking](./06-how-reasoning-models-spend-extra-time-thinking.md) | Next: [U8 How MCP connects an agent to tools and data](./08-how-mcp-connects-an-agent-to-tools-and-data.md)

Related: [3.5 Function calling](../concepts/03-prompts-and-structured-output/03-05-function-calling.md), [6.3 Designing a tool](../concepts/06-agents-and-tools/06-03-designing-a-tool.md), [U8 How MCP connects an agent to tools and data](./08-how-mcp-connects-an-agent-to-tools-and-data.md)

Go deeper: [Structured outputs and function calling](https://www.masterdexter.io/learn/llm-fundamentals/structured-outputs-and-function-calling)
