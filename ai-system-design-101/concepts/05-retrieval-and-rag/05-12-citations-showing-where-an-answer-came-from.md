# 5.12 Citations: showing where an answer came from

How to show which document an answer came from, and how to check that the citation is real.

[DIAGRAM: retrieved chunks with ids and source details going into the prompt, the model's answer with ids after each claim, and your code checking each id against the retrieved set and turning it into a link to the document section.]

A citation shows the user which document and section an answer came from, so they can check it instead of trusting it.

To make citations possible, give every retrieved chunk an id and keep its document name, section, page and link next to it.

Put the ids in the prompt with each chunk, ask the model to cite the id after each claim, and let your code turn the ids into links.

Then check the citations in code: an id that was not in the retrieved set is invented, and you can check that a quoted sentence appears in the cited chunk.

Some providers return citations as part of the API response, so check your provider's docs before you build this yourself.

A valid citation only proves the chunk was in the prompt, not that it supports the claim, so for high-stakes answers add a check that the cited text says what the answer says.

Citations also make wrong answers easier to find, because users and reviewers can open the source and see the problem.

## What breaks in production

- a cited id that doesn't exist in the retrieved chunks
- the right document cited for a claim it doesn't make
- a citation link that points to a page that moved or to a document version that was replaced

## Try it

Take 10 answers from your system, open every cited source, and count how many claims the cited text supports.

---

Part 1: Concepts > Retrieval and RAG | Last checked: December 2026

Previous: [5.11 Metadata filters and access control](./05-11-metadata-filters-and-access-control.md) | Next: [5.13 Keeping the index fresh](./05-13-keeping-the-index-fresh.md)

Related: [5.4 Chunking](./05-04-chunking.md), [12.5 Retrieve, generate, verify](../12-design-patterns/12-05-retrieve-generate-verify.md), [U13 How AI web search with citations works](../../under-the-hood/13-how-ai-web-search-with-citations-works.md)

Go deeper: [Retrieval and RAG](https://www.masterdexter.io/learn/retrieval-and-rag)
