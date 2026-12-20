# 13.3 Design a semantic cache

A short answer frame for a cache that reuses answers for questions that mean the same thing.

[DIAGRAM: a query going through a normaliser, an exact-match lookup, then an embedding search scoped by tenant and language, with a hit returning the stored answer and a miss running the full pipeline and storing the new answer with its source IDs.]

1. clarify: which answers depend on the user's own data or change over time, how often the sources change, and what a wrong cached answer costs
2. components: a normaliser, an exact-match layer keyed by the normalised query plus tenant, language, model and prompt version, a semantic layer that searches query embeddings scoped by tenant and language, and a miss path that runs the full pipeline
3. data flow: normalise, check the exact match, then the semantic match above a similarity threshold, and on a miss run the pipeline and store the answer with the IDs of its source documents if it is safe to cache
4. trade-offs: a stricter threshold gives fewer wrong hits and fewer hits, narrower keys prevent leakage and reduce reuse, and invalidating by source keeps answers fresh with a TTL as a backstop
5. evaluate: label a few hundred query pairs as same or different intent, pick the threshold that keeps wrong hits near zero, then track hit rate per layer and review sampled hits
6. cost and latency: a hit skips the model call entirely, so measure your real repeat rate in logs before you promise any saving

Don't cache answers that depend on one user's data, answers that change often, or anything a guardrail flagged.

## What breaks in production

- one user's answer served to another user because the key didn't include the tenant or user
- 2 questions with similar embeddings and opposite meanings, like how to cancel an order and how to stop a cancellation
- a policy answer served for weeks after the policy changed

## Try it

Pull one week of queries from your logs and count how many are exact repeats and how many are near repeats.

---

Part 1: Concepts > Interview corner | Last checked: December 2026

Previous: [13.2 Design RAG over company documents](./13-02-design-rag-over-company-documents.md) | Next: [13.4 Cut an LLM bill in half](./13-04-cut-an-llm-bill-in-half.md)

Related: [9.4 Caching LLM responses](../09-production/09-04-caching-llm-responses.md), [C26 Exact cache vs semantic cache](../../which-one-to-choose/26-exact-cache-vs-semantic-cache.md), [U22 How semantic caching matches similar questions](../../under-the-hood/22-how-semantic-caching-matches-similar-questions.md)

Go deeper: [Design a semantic cache](https://www.masterdexter.io/learn/career-and-interviews/questions/design-semantic-cache)
