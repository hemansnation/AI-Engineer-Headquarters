# P24 How Perplexity's answer engine searches the web

Source: [Vespa blog, Perplexity builds AI search at scale on Vespa.ai](https://blog.vespa.ai/perplexity-builds-ai-search-at-scale-on-vespa-ai/), the vendor's account written by Vespa's CEO, which describes what the retrieval layer has to do in general terms and gives no detail of Perplexity's own components or models.

What a search vendor says about the retrieval layer behind Perplexity's answer engine.

[DIAGRAM: a question going to a search engine that holds each document's text, embeddings and metadata together, finds candidates, ranks them with machine-learned models, and passes the top documents to the LLM that writes the answer.]

## Problem

An answer engine can only be as good as the documents it gives the model, and the post says that for Perplexity this means searching billions of web pages and user files in about 100 milliseconds, thousands of times per second.

## What they built

According to the post:

1. each document is stored with its text, vector embeddings, structured metadata and signals, and updated in real time
2. candidate documents are found using all of these together
3. machine-learned ranking models then decide which documents go to the LLM
4. this runs across many nodes that index, search and run inference locally, with node failures and upgrades handled automatically

The post cites no Perplexity source and quotes no one from Perplexity, so read it as Vespa's description, not as Perplexity's published design.

## What you can take from it

- keep text, embeddings and metadata on the same document, so one query can filter, match and rank in one place
- add a ranking step between retrieval and the model, because the model only sees the few documents you send it
- set a latency budget for retrieval before you choose a search engine

---

Part 4: Inside real AI products | Last checked: December 2026

Previous: [P23 How Airbnb migrated thousands of test files with LLMs](./23-how-airbnb-migrated-thousands-of-test-files-with-llms.md) | Next: [P25 How Netflix uses one foundation model for recommendations](./25-how-netflix-uses-one-foundation-model-for-recommendations.md)

Related: [U13 How AI web search with citations works](../under-the-hood/13-how-ai-web-search-with-citations-works.md), [5.8 Hybrid search](../concepts/05-retrieval-and-rag/05-08-hybrid-search.md), [5.9 Reranking](../concepts/05-retrieval-and-rag/05-09-reranking.md)

Go deeper: [Answer engine teardown](https://www.masterdexter.io/learn/teardowns/answer-engine)
