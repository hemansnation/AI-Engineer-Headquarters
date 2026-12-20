# 4.2 Chat history and conversation memory

How a chat remembers earlier messages when the model itself remembers nothing.

[DIAGRAM: a chat at turn 1, turn 10 and turn 30, with the app loading stored messages from a database and the request to the model growing longer at each turn.]

Most LLM APIs are stateless, so the model doesn't remember the earlier messages in a chat on its own.

What looks like memory is your application storing each message and sending the conversation again with every new turn.

So you keep a messages table keyed by conversation id, with the role, the content and any tool calls and tool results, and you load it when the next message arrives.

Some providers can store the conversation on their side for you, but the model still reads that history as input on every turn, so check your provider's docs for how it is billed.

Because the history is sent each time, turn 30 costs more and takes longer than turn 1, and a long chat will eventually not fit in the context window.

The common options are to send only the last few turns, to summarize older turns, or to search older messages and bring back only the relevant ones.

Whichever you pick, keep the full history in your database, because what you send to the model and what you store are 2 different things.

## What breaks in production

- a tool call dropped from the history while its tool result is kept, which many APIs reject as an invalid message order
- the wrong conversation id loaded, so one user sees another user's chat
- a history window that cuts in the middle of a turn, so the model sees an answer without its question

## Try it

Print the token count of the history you send at turn 1, 10 and 30 of a real conversation, and decide where your cut-off should be.

---

Part 1: Concepts > Context and memory | Last checked: December 2026

Previous: [4.1 Context engineering: what goes into each call](./04-01-context-engineering-what-goes-into-each-call.md) | Next: [4.3 Summarizing long conversations](./04-03-summarizing-long-conversations.md)

Related: [4.3 Summarizing long conversations](./04-03-summarizing-long-conversations.md), [4.6 Context budget: what to cut first](./04-06-context-budget-what-to-cut-first.md), [2.3 Context window: what the model can see](../02-llm-calls/02-03-context-window-what-the-model-can-see.md)

Go deeper: [Context windows](https://www.masterdexter.io/learn/llm-fundamentals/context-windows)
