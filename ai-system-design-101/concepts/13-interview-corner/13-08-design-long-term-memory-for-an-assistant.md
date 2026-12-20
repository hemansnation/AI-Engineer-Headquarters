# 13.8 Design long-term memory for an assistant

A short answer frame for an assistant that remembers useful facts about a user across conversations.

[DIAGRAM: a session ending, a model extracting candidate facts, a filter keeping durable ones, a store keyed by user with source and dates, and a later conversation retrieving only the relevant facts within a token budget.]

1. clarify: what to remember (preferences, facts about the user, past tasks), the privacy rules and consent, and whether users can see and control what is stored
2. components: working memory for the current conversation, episodic memory for summaries of past sessions, semantic memory for facts like preferences, procedural memory for standing rules, and a page where users view, edit and delete memories
3. data flow: after a session a model proposes facts linked to the turn they came from, a filter keeps durable facts and drops one-off details and blocked sensitive categories, each fact is stored with the user ID, source and dates, and at query time only relevant facts within a token budget are retrieved
4. trade-offs: a strict write filter protects privacy and drops some useful context, a small retrieval budget avoids noise and can miss a relevant fact, and memory keyed per user and tenant prevents leaks at the cost of more testing
5. evaluate: test conversations where memory should change the answer and where it shouldn't, plus how often users correct or delete memories in production
6. cost and latency: extraction runs after the session, off the request path, and retrieved memory stays small

When a new fact contradicts an old one, the new fact replaces it and the old one is kept as history.

## What breaks in production

- a sensitive fact stored without the user's consent
- an old fact used confidently after the user's situation changed
- one user's memory retrieved in another user's conversation

## Try it

Write 10 test conversations, 5 where a remembered fact should change the answer and 5 where it shouldn't, and score your assistant on both.

---

Part 1: Concepts > Interview corner | Last checked: December 2026

Previous: [13.7 Design text-to-SQL for business users](./13-07-design-text-to-sql-for-business-users.md) | Next: [U1 How an LLM picks the next token](../../under-the-hood/01-how-an-llm-picks-the-next-token.md)

Related: [4.4 Short-term and long-term memory](../04-context-and-memory/04-04-short-term-and-long-term-memory.md), [4.5 Per-user memory and privacy](../04-context-and-memory/04-05-per-user-memory-and-privacy.md), [C10 Agent memory vs RAG](../../which-one-to-choose/10-agent-memory-vs-rag.md)

Go deeper: [Design agent memory](https://www.masterdexter.io/learn/career-and-interviews/questions/design-agent-memory)
