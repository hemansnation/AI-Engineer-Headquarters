# 5.10 Query rewriting

How to turn what the user typed into a query that search can work with.

[DIAGRAM: a follow-up message and its chat history going into an LLM call that writes a standalone search query, with the original question kept aside and passed to the answer step.]

Users don't write search queries, they write questions, and many of them only make sense with the conversation before them, like "what about the second one?".

Query rewriting is an LLM call before retrieval that turns the user's message into a better search query, for example a standalone question that names what the second one refers to.

You can also split a complex question into a few smaller queries and search for each, or generate a short hypothetical answer and search with that, since it looks more like your documents than the question does.

Keep the user's original question for the answer step, because the rewrite is only for search.

Every rewrite adds an LLM call, so it adds cost and latency, and you can skip it when the message is already a clear standalone question.

Log the original and the rewritten query together, because a rewrite that changed the meaning looks like a retrieval failure until you see both.

## What breaks in production

- a rewrite that adds a constraint the user never asked for, so search looks for the wrong thing
- a rewrite that drops the product code from the question
- every message rewritten, including clear ones, adding a full LLM call to each reply

## Try it

Take 10 follow-up questions from real chats, rewrite them, and read the original and rewritten versions side by side before you check retrieval.

---

Part 1: Concepts > Retrieval and RAG | Last checked: December 2026

Previous: [5.9 Reranking](./05-09-reranking.md) | Next: [5.11 Metadata filters and access control](./05-11-metadata-filters-and-access-control.md)

Related: [4.2 Chat history and conversation memory](../04-context-and-memory/04-02-chat-history-and-conversation-memory.md), [5.14 Agentic RAG: when retrieval needs a plan](./05-14-agentic-rag-when-retrieval-needs-a-plan.md), [5.7 Similarity search](./05-07-similarity-search.md)

Go deeper: [Query rewriting](https://www.masterdexter.io/learn/retrieval-and-rag/query-rewriting)
