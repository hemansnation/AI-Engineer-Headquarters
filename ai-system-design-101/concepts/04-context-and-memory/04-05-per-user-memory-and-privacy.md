# 4.5 Per-user memory and privacy

How to keep each user's memory theirs: scoped, visible to them, and deletable.

[DIAGRAM: a memory store split by user id and tenant id, with the backend adding the signed-in user's filter to every read and write, and a delete request removing the memory from the database, the vector index and the cache.]

Once your app remembers things about users, every memory has an owner, and every read and write has to be limited to that owner.

So each memory row or vector carries the user id, and the tenant id in a business product, and the filter is applied in your backend from the signed-in session, never from something the model or the prompt provides.

Users should be able to see what you stored about them, correct it and delete it, and a delete has to reach every place the memory lives, including the vector index, caches and copies in logs.

Many privacy laws give users the right to ask for their data to be deleted, so check which rules apply to your product before you store anything.

Save only what the product needs, because a health detail mentioned in passing becomes sensitive data the moment you store it.

For example, a fitness assistant may need the user's training goal and the days they can train, but it doesn't need the name of their doctor or their employer.

## What breaks in production

- a vector search without the user filter, so one user's memory appears in another user's answer
- a deleted memory that still sits in the vector index or a cache
- sensitive details saved from casual messages that the user never meant to store

## Try it

Save a memory as one test user, then ask matching questions as a second test user, and check that nothing from the first user comes back.

---

Part 1: Concepts > Context and memory | Last checked: December 2026

Previous: [4.4 Short-term and long-term memory](./04-04-short-term-and-long-term-memory.md) | Next: [4.6 Context budget: what to cut first](./04-06-context-budget-what-to-cut-first.md)

Related: [8.6 PII and data leakage](../08-guardrails-and-security/08-06-pii-and-data-leakage.md), [5.11 Metadata filters and access control](../05-retrieval-and-rag/05-11-metadata-filters-and-access-control.md), [4.4 Short-term and long-term memory](./04-04-short-term-and-long-term-memory.md)

Go deeper: [Data leakage and PII](https://www.masterdexter.io/learn/security-and-governance/data-leakage-and-pii)
