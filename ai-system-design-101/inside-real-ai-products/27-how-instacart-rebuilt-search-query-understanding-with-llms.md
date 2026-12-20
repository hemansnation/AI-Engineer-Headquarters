# P27 How Instacart rebuilt search query understanding with LLMs

Source: [Instacart, Building the intent engine: how Instacart is revamping query understanding with LLMs](https://company.instacart.com/tech-innovation/building-the-intent-engine-how-instacart-is-revamping-query-understanding-with-llms)

How Instacart runs a large model offline for common searches and a small fine-tuned model in real time for rare ones.

[DIAGRAM: a search query checked against a cache filled offline by a large model with retrieved Instacart context, cache hits answered at once, and cache misses sent to a small fine-tuned model that tags product, brand and attributes in real time.]

## Problem

Shoppers type queries like "bread no gluten", and the post says the old system struggled with broad queries, noisy click labels and rare tail queries, with a separate model for each query understanding task.

## What they built

1. category classification where an LLM reranks retrieved candidate categories with Instacart context, and a similarity check drops predictions that don't match the query
2. query rewrites with 3 separate prompts for substitutes, broader queries and synonyms, instead of 1 generic prompt
3. an offline teacher pipeline that runs a large model with retrieved context on frequent queries and stores the checked results as a cache and a training set
4. a real-time student, Llama-3-8B fine-tuned with LoRA on that data, for queries that miss the cache
5. LoRA weights merged into the base model and a move to H100 GPUs, which brought latency from nearly 700ms to the 300ms target

Instacart reports that rewrite coverage went from 50% of search traffic to over 95% with 90%+ precision, and that caching meant only 2% of queries needed real-time inference.

## What you can take from it

- run the expensive model offline on frequent inputs and cache the results, then use a small model only for what the cache misses
- use the large model's checked outputs as training data for the small one
- split one vague prompt into several narrow prompts when the task has distinct kinds of answers

---

Part 4: Inside real AI products | Last checked: December 2026

Previous: [P26 How Instacart's Maple runs millions of LLM prompts in batch](./26-how-instacart-s-maple-runs-millions-of-llm-prompts-in-batch.md) | Next: [P28 How Duolingo makes lessons with LLMs and experts](./28-how-duolingo-makes-lessons-with-llms-and-experts.md)

Related: [5.10 Query rewriting](../concepts/05-retrieval-and-rag/05-10-query-rewriting.md), [11.4 Distillation](../concepts/11-changing-the-model/11-04-distillation.md), [11.2 LoRA in one picture](../concepts/11-changing-the-model/11-02-lora-in-one-picture.md)

Go deeper: [Query rewriting](https://www.masterdexter.io/learn/retrieval-and-rag/query-rewriting)
