# U13 How AI web search with citations works

The general path from your question to an answer with links in assistants that search the web.

[DIAGRAM: a question becoming several search queries, a search API returning results, pages fetched and split into passages, the best passages placed in the prompt with IDs, and the answer citing those IDs mapped back to URLs.]

You are following the general pattern behind AI answers with web citations.

Each product's internals differ and most aren't fully published, so read this as the common shape, not any one product's design.

## Step by step

1. the model or a classifier decides the question needs fresh information from the web
2. the model rewrites the question into one or more search queries
3. a search index or search API returns ranked results with URLs and snippets
4. the system fetches some of the pages, extracts the main text and splits it into passages
5. the most relevant passages go into the prompt, each tagged with an ID linked to its URL
6. the model writes the answer and marks which passage supports each claim
7. the app turns those markers into links the user can open

## Why it matters

A citation shows which source the model used, not that the claim is correct, because a model can cite a page that doesn't say what its sentence says.

If you build this, check that cited passages support the claims, and keep fetched text separate from your instructions, because a web page can carry prompt injection.

## What breaks in production

- a citation pointing to a page that says something different from the sentence it supports
- a low-quality page ranking high and the model repeating it as fact
- hidden text on a fetched page telling the model to ignore its instructions

---

Part 2: Under the hood | Last checked: December 2026

Previous: [U12 How a reranker reorders search results](./12-how-a-reranker-reorders-search-results.md) | Next: [U14 How a deep research agent plans, searches and writes](./14-how-a-deep-research-agent-plans-searches-and-writes.md)

Related: [5.12 Citations: showing where an answer came from](../concepts/05-retrieval-and-rag/05-12-citations-showing-where-an-answer-came-from.md), [P24 How Perplexity's answer engine searches the web](../inside-real-ai-products/24-how-perplexity-s-answer-engine-searches-the-web.md), [U21 How prompt injection hides in a web page or email](./21-how-prompt-injection-hides-in-a-web-page-or-email.md)

Go deeper: [Answer engine](https://www.masterdexter.io/learn/teardowns/answer-engine)
