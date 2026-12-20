# P19 How Cursor indexes a codebase securely

Source: [Cursor blog, secure codebase indexing](https://cursor.com/blog/secure-codebase-indexing)

How Cursor reuses a teammate's index so code search is ready in seconds, without showing results for code you don't have.

[DIAGRAM: a developer's machine hashing files into a Merkle tree, sending only changed branches and a similarity hash to the server, the server starting from a teammate's index, and search results filtered against the client's file hashes before they come back.]

## Problem

Indexing a large repository for semantic search can take hours, and Cursor says clones of the same codebase average 92% similarity across users in an organization, so most of that work was being repeated.

## What they built

1. the client hashes every file into a Merkle tree, so a small edit changes only the hashes on the path to the root, and only differing branches are synced
2. changed files are split into syntactic chunks and embedded in the background, with embeddings cached by chunk content
3. a new user's client sends a similarity hash (simhash) of its tree, and the server looks for a close index from the same team to start from
4. the server keeps the client's file hashes as proof of access and drops any search result for a file the client can't prove it has

Cursor reports that for the median repo, time to first query dropped from 7.87 seconds to 525 milliseconds, and at the 99th percentile from 4.03 hours to 21 seconds.

## What you can take from it

- cache embeddings by a hash of the chunk content, so unchanged code is never embedded twice
- when an index is shared across users, filter results by what each user can already access, not only by what the index contains
- measure the time until the first useful query, because that is what the user waits for

---

Part 4: Inside real AI products | Last checked: December 2026

Previous: [P18 How Notion runs vector search](./18-how-notion-runs-vector-search.md) | Next: [P20 How GitHub Copilot finds the right code](./20-how-github-copilot-finds-the-right-code.md)

Related: [5.13 Keeping the index fresh](../concepts/05-retrieval-and-rag/05-13-keeping-the-index-fresh.md), [8.8 Access control in RAG](../concepts/08-guardrails-and-security/08-08-access-control-in-rag.md), [U15 How a coding agent reads a repo, edits code and runs tests](../under-the-hood/15-how-a-coding-agent-reads-a-repo-edits-code-and-runs-tests.md)

Go deeper: [Coding agents](https://www.masterdexter.io/learn/agents-and-tool-use/coding-agents)
