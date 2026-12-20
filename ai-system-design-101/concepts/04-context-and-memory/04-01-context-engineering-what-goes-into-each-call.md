# 4.1 Context engineering: what goes into each call

How you decide what the model sees on each request, and what you leave out.

[DIAGRAM: one request box split into labelled parts (system prompt, user message, chat history, retrieved documents, tool definitions, tool results) with some parts kept and some crossed out before the request goes to the model.]

Every LLM call starts from zero, because the model only sees the request you send and keeps nothing from the call before it.

So whatever the model needs for the job has to be inside that request: the system prompt, the user's message, chat history, retrieved documents, tool definitions and results from earlier tool calls.

Context engineering is deciding, for each call, which of these pieces go in, how much of each, and in what order.

For example, a support assistant answering a refund question needs the customer's order record and the refund policy, but it doesn't need 40 earlier messages about a different order or 25 tool definitions it will never use.

Extra context is not free, because every token adds cost and latency, and text that has nothing to do with the question can pull the answer in the wrong direction.

Log the exact request your code sends, since the prompt you wrote in your editor is rarely what the model receives once history, documents and tool results are added.

If 2 pieces disagree, like an old tool result and a fresh one, remove the old one instead of hoping the model picks the right one.

## What breaks in production

- a tool result from 10 turns ago still in the context, so the model answers with an old order status
- every tool definition sent on every call, so the model picks a similar-sounding wrong tool
- retrieved text that contradicts the system prompt, with nothing in your code deciding which one wins

## Try it

Log the full request for 5 real calls, mark each part as needed or not needed for that answer, and remove one part that no answer needed.

---

Part 1: Concepts > Context and memory | Last checked: December 2026

Previous: [3.8 Prompt caching](../03-prompts-and-structured-output/03-08-prompt-caching.md) | Next: [4.2 Chat history and conversation memory](./04-02-chat-history-and-conversation-memory.md)

Related: [C3 Prompt engineering vs context engineering](../../which-one-to-choose/03-prompt-engineering-vs-context-engineering.md), [4.6 Context budget: what to cut first](./04-06-context-budget-what-to-cut-first.md), [P3 How Anthropic thinks about context for agents](../../inside-real-ai-products/03-how-anthropic-thinks-about-context-for-agents.md)

Go deeper: [Context engineering](https://www.masterdexter.io/learn/prompt-and-context-engineering/context-engineering)
