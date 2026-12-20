# P21 How GitHub Copilot's agentic memory works

Source: [GitHub blog, Building an agentic memory system for GitHub Copilot](https://github.blog/2026-01-09-building-an-agentic-memory-system-for-github-copilot)

How Copilot agents save facts about a repository with citations and check them against the current code before using them.

[DIAGRAM: a code review agent storing a memory with citations to 3 file locations, a coding agent loading recent memories at the start of a session, checking the cited lines, and either using the memory or storing a corrected one.]

## Problem

Copilot agents start each session from scratch, and the post says the hard part of memory is keeping stored facts valid as code changes across branches and over time.

## What they built

1. an agent stores a memory through a tool call when it finds something likely to matter later, with a subject, the fact, citations to code locations and a reason
2. at the start of a session, the most recent memories for that repository go into the prompt
3. before using a memory, the agent is prompted to check the cited code, store a corrected memory if the code disagrees, and store a valid one again to refresh its timestamp
4. memories stay in one repository, are created only by contributors with write permission, and are off by default

Instead of cleaning the memory pool offline, the design relies on the post's point that retrieval is hard to solve but easy to verify.

GitHub reports that in A/B tests the Copilot coding agent's pull request merge rate was 90% with memories and 83% without.

## What you can take from it

- store a source with every memory, so the agent can check it instead of trusting it
- give memory the same permissions as the data it describes
- test your memory system by seeding it with wrong facts and checking that the agent corrects them

---

Part 4: Inside real AI products | Last checked: December 2026

Previous: [P20 How GitHub Copilot finds the right code](./20-how-github-copilot-finds-the-right-code.md) | Next: [P22 How Spotify's background coding agent Honk opens pull requests](./22-how-spotify-s-background-coding-agent-honk-opens-pull-requests.md)

Related: [6.6 Agent memory and state](../concepts/06-agents-and-tools/06-06-agent-memory-and-state.md), [C10 Agent memory vs RAG](../which-one-to-choose/10-agent-memory-vs-rag.md), [U18 How AI memory features remember you across chats](../under-the-hood/18-how-ai-memory-features-remember-you-across-chats.md)

Go deeper: [Agent memory](https://www.masterdexter.io/learn/agents-and-tool-use/agent-memory)
