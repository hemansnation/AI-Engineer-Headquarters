# C10 Agent memory vs RAG

Whether the system should remember what happened with a user or look up facts from your documents.

[DIAGRAM: A memory store fed by past conversations and agent actions for one user, and a document index fed by company documents, both feeding the context of the next model call.]

RAG retrieves from a corpus of documents that you own and maintain, like policies, manuals or code, and the same documents serve every user who is allowed to see them.

Agent memory stores what the system learns while it works, like a user's preferences, a decision made earlier or the result of a past task, and it is usually scoped to one user, one agent or one thread.

Both end up as text in the context, but documents come from your ingestion pipeline while memories are written by the agent or your code during conversations, so memory needs rules for what to save, update and delete.

## How they differ

| | RAG | Agent memory |
|---|---|---|
| Source | documents you ingest | conversations and actions |
| Scope | a shared corpus with access rules | per user, agent or thread |
| Who writes it | your ingestion pipeline | the agent or your code at run time |
| Main risk | stale or missing documents | wrong, outdated or private facts remembered |

## Pick RAG when

- the answer lives in documents that exist before the conversation starts
- the facts must be the same for every user who asks

## Pick agent memory when

- the next session should continue from the last one, like remembering a user's project or preference
- an agent runs long tasks and needs the results of its earlier steps

## You can use both

An assistant can retrieve the leave policy from your documents and also remember that this user already asked for an exception last week.

---

Part 3: Which one to choose | Last checked: December 2026

Previous: [C9 RAG vs GraphRAG](./09-rag-vs-graphrag.md) | Next: [C11 Chunk by size vs chunk by structure](./11-chunk-by-size-vs-chunk-by-structure.md)

Related: [4.4 Short-term and long-term memory](../concepts/04-context-and-memory/04-04-short-term-and-long-term-memory.md), [6.6 Agent memory and state](../concepts/06-agents-and-tools/06-06-agent-memory-and-state.md), [U18 How AI memory features remember you across chats](../under-the-hood/18-how-ai-memory-features-remember-you-across-chats.md)

Go deeper: [Agent memory](https://www.masterdexter.io/learn/agents-and-tool-use/agent-memory)
