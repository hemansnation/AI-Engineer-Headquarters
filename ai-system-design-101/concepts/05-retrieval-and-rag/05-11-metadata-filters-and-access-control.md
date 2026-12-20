# 5.11 Metadata filters and access control

How to limit search to the right documents, and to the documents the user is allowed to see.

[DIAGRAM: chunks in an index tagged with source, date, product and allowed groups, and the backend adding the signed-in user's groups and a product filter to the search so only matching chunks can be returned.]

Every chunk can carry metadata next to its vector, like the source, the document date, the product, the department and who is allowed to see it.

Metadata filters narrow the search to the chunks that match, for example only the current version of a policy or only documents for the product the user is asking about.

Access control uses the same mechanism: each chunk stores the users, groups or tenant allowed to read it, and every query is filtered to what the signed-in user can access.

That filter has to come from your backend and your authentication, never from the model or the user's prompt, because asking the model to ignore documents the user shouldn't see is not access control.

Apply the filter inside the search, because if you search first and filter afterwards, you may get 1 result instead of 5, or none.

Permissions change in the source system, so your ingestion has to sync them, otherwise someone who lost access can still get answers from those documents.

## What breaks in production

- a permission removed in the source system but still present in the index
- a prompt that tells the model to skip restricted documents instead of a real filter
- a filter applied after top k, so users with narrow access get almost no results

## Try it

Create a test user with access to only one folder, ask questions answered only in other folders, and check that no chunk from those folders comes back.

---

Part 1: Concepts > Retrieval and RAG | Last checked: December 2026

Previous: [5.10 Query rewriting](./05-10-query-rewriting.md) | Next: [5.12 Citations: showing where an answer came from](./05-12-citations-showing-where-an-answer-came-from.md)

Related: [8.8 Access control in RAG](../08-guardrails-and-security/08-08-access-control-in-rag.md), [4.5 Per-user memory and privacy](../04-context-and-memory/04-05-per-user-memory-and-privacy.md), [5.6 Vector databases](./05-06-vector-databases.md)

Go deeper: [Metadata filtering and access control](https://www.masterdexter.io/learn/retrieval-and-rag/metadata-filtering-and-access-control)
