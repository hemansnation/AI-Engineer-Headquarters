# 4.3 Summarizing long conversations

How to keep a long chat going by replacing older turns with a summary, without losing the details that matter.

[DIAGRAM: a long list of chat turns where the older turns are compressed by an LLM call into one summary block, next to a small box of key facts, followed by the last few turns kept word for word.]

When a conversation gets too long to send in full, a common fix is to replace the older turns with a summary and keep only the recent turns word for word.

The summary is written by an extra LLM call, usually triggered when the history crosses a token limit you set, not on every message.

So the request becomes your system prompt, the summary of everything before, the last few turns, and the new message.

The risk is that a summary keeps the general topic but drops the details the user cares about, like an order number, a date or a decision they already made.

For those, store key facts as structured fields, for example the order id and the user's stated constraints, and send them next to the summary instead of trusting prose to keep them.

If you summarize the summary again and again, small mistakes add up, so it is safer to rebuild it from the stored original messages from time to time.

Keep the original messages in your database, because you need them to debug the summary and to answer questions the summary lost.

## What breaks in production

- the summary drops the order number, so the assistant asks the user for it again
- the summary states something the user never said, and every later answer builds on it
- summarizing on every turn, which adds an extra call's cost and latency to each reply

## Try it

Summarize one long real conversation, then answer 5 questions about details from its first turns using only the summary, and count how many it can still answer.

---

Part 1: Concepts > Context and memory | Last checked: December 2026

Previous: [4.2 Chat history and conversation memory](./04-02-chat-history-and-conversation-memory.md) | Next: [4.4 Short-term and long-term memory](./04-04-short-term-and-long-term-memory.md)

Related: [4.2 Chat history and conversation memory](./04-02-chat-history-and-conversation-memory.md), [4.6 Context budget: what to cut first](./04-06-context-budget-what-to-cut-first.md), [4.4 Short-term and long-term memory](./04-04-short-term-and-long-term-memory.md)

Go deeper: [Context compression](https://www.masterdexter.io/learn/prompt-and-context-engineering/context-compression)
