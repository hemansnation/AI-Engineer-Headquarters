# 4.4 Short-term and long-term memory

What the model can use inside one conversation, and what your app has to save for the next one.

[DIAGRAM: 2 sessions a week apart: on the left, short-term memory inside one context window, and in the middle a memory store where the app writes facts after session 1 and reads them back into the context of session 2.]

Short-term memory is what the model can use inside the current conversation or task, which is the history and working state you send in the context window.

Long-term memory is information your application saves outside the model so it can be used in a later session, like a preference, a past decision or a fact about the user's project.

The model's weights don't change from your users' chats, so long-term memory is a storage and retrieval system that you design.

You decide what is worth saving, when to write it, how to update it when it changes, and how to bring the right piece back into context later.

For example, if a user tells a recipe assistant they are vegetarian, that fact should be saved and loaded next week, but the dish they asked about yesterday probably shouldn't.

Often a small profile table with a few known fields is enough, and you only need vector search over memories when the facts are many and don't fit a fixed shape.

## What breaks in production

- a one-time request saved as a permanent preference, so every later answer follows it
- an old memory that contradicts what the user said today, with no rule for which one wins
- too many memories loaded into every call, so unrelated facts change the answer

## Try it

Write down 5 facts your users would expect you to remember next week and 5 you should forget, then check what your app stores for each.

---

Part 1: Concepts > Context and memory | Last checked: December 2026

Previous: [4.3 Summarizing long conversations](./04-03-summarizing-long-conversations.md) | Next: [4.5 Per-user memory and privacy](./04-05-per-user-memory-and-privacy.md)

Related: [4.5 Per-user memory and privacy](./04-05-per-user-memory-and-privacy.md), [C10 Agent memory vs RAG](../../which-one-to-choose/10-agent-memory-vs-rag.md), [U18 How AI memory features remember you across chats](../../under-the-hood/18-how-ai-memory-features-remember-you-across-chats.md)

Go deeper: [Agent memory](https://www.masterdexter.io/learn/agents-and-tool-use/agent-memory)
