# 3.5 Function calling

How a model asks your code to run a function, and why your code stays in control.

[DIAGRAM: the app sending tool definitions with a question, the model returning a tool call with arguments, the app running the function and sending the result back, and the model writing the final answer.]

Function calling, also called tool use, lets the model ask your code to run a function, like looking up an order or searching documents, when it needs data or an action it can't do itself.

You send the model a list of tools, each with a name, a description and a JSON schema for its arguments.

When the model decides a tool is needed, it returns a tool call with the name and the arguments instead of a final answer.

The model doesn't run anything itself, so your code runs the function and sends the result back in the next request, and the model uses it to answer or to call another tool, which is the loop agents are built on.

Because your code runs the function, your code decides what is allowed, so check permissions, validate the arguments and ask a person to approve actions that change data or spend money.

The tool description works like a prompt, so write it the way you would explain the tool to a new colleague: what it does, when to use it and what it returns.

Treat tool results as untrusted input too, because a web page or an email returned by a tool can contain instructions.

## What breaks in production

- arguments with a wrong ID or format that your code runs without validation
- 2 tools with similar descriptions, so the model keeps picking the wrong one
- a tool error returned as a raw stack trace, so the model can't work out how to recover

## Try it

Log every tool call in your app for a day and check how many had wrong arguments or went to the wrong tool.

---

Part 1: Concepts > Prompts and structured output | Last checked: December 2026

Previous: [3.4 Structured output: getting JSON back](./03-04-structured-output-getting-json-back.md) | Next: [3.6 Validating model output](./03-06-validating-model-output.md)

Related: [U7 How function calling works under the hood](../../under-the-hood/07-how-function-calling-works-under-the-hood.md), [6.3 Designing a tool](../06-agents-and-tools/06-03-designing-a-tool.md), [C6 MCP vs function calling](../../which-one-to-choose/06-mcp-vs-function-calling.md)

Go deeper: [Structured outputs and function calling](https://www.masterdexter.io/learn/llm-fundamentals/structured-outputs-and-function-calling)
