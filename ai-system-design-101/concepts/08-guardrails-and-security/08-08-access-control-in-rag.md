# 8.8 Access control in RAG

How to make sure retrieval only returns documents the user is allowed to see.

[DIAGRAM: a user query carrying the user's identity and groups from authentication into vector search, a permission filter applied inside the search, and only allowed chunks reaching the model, with a chunk from an HR document stopped at the filter.]

When you put company documents into one vector index, the index doesn't know that the salary sheet is only for HR unless you store that with it.

If retrieval returns a chunk the user isn't allowed to see, the model will use it in the answer, and a system prompt telling it not to reveal confidential data won't reliably stop that.

So store permission information with every chunk, like the users, groups or roles that can read the source document, copied from the system the document came from.

At query time, take the user's identity from your authentication, never from the prompt, and apply it as a filter inside the search, so forbidden chunks are never retrieved.

Filtering after retrieval also keeps them out, but it can leave you with too few results when most of the top matches get removed.

Permissions change, so sync them when someone moves team or a document is reshared, the same way you keep content fresh.

Apply the same rule to everything built on retrieval, like caches, summaries and agent memory, because they can carry content around the filter.

## What breaks in production

- a shared answer cache that gives an HR answer to an employee who asked the same question
- permissions copied once at ingestion and never updated after a document was made private
- the user's role passed in the prompt, so a user can claim to be an admin

## Try it

Sign in as the user with the fewest permissions, ask about a document they shouldn't see, and check in the trace whether any of its chunks were retrieved.

---

Part 1: Concepts > Guardrails and security | Last checked: December 2026

Previous: [8.7 Agent permissions and sandboxing](./08-07-agent-permissions-and-sandboxing.md) | Next: [8.9 Red teaming before launch](./08-09-red-teaming-before-launch.md)

Related: [5.11 Metadata filters and access control](../05-retrieval-and-rag/05-11-metadata-filters-and-access-control.md), [8.6 PII and data leakage](./08-06-pii-and-data-leakage.md), [13.2 Design RAG over company documents](../13-interview-corner/13-02-design-rag-over-company-documents.md)

Go deeper: [Access control for RAG and agents](https://www.masterdexter.io/learn/security-and-governance/access-control-for-rag-and-agents)
