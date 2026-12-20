# 1.4 What changed in AI systems in 2026

5 changes from 2026 that affect how you design and build AI systems, each linked to its source.

[DIAGRAM: a 2026 timeline with the 5 changes as points, each labelled with the part of the system it affects: model calls, context, agent instructions, tool servers and coding workflow.]

Thinking became the default on some of the newest models, for example on Anthropic's Claude 5 models, where the model decides on each request whether to reason and how much, so latency and output tokens vary more between requests.

Anthropic made a 1M-token context window generally available in March 2026 at the same per-token rate across the whole window, but a bigger window doesn't mean the model uses every detail well, so choosing what goes into the context still matters.

Agent skills became a shared format, with Anthropic reporting more than 70 agent platforms that support them, including ChatGPT, Cursor, GitHub Copilot and VS Code, and the standard moved to the Agentic AI Foundation under the Linux Foundation in October 2026, so a skill you write is no longer tied to one vendor's agent.

MCP's 2026-07-28 specification made the protocol stateless, so a server no longer needs a session handshake and any request can land on any server instance behind a plain load balancer.

Background coding agents became a normal workflow, where you assign a task and the agent comes back with a pull request, and GitHub reports that its coding agent now reviews and scans its own changes before it opens one.

## What breaks in production

- timeouts sized for fast answers, while the model now decides to think longer on some requests
- a whole document set put into a 1M-token window with no eval on whether answers got better
- an MCP server that still depends on sessions, so it needs sticky routing behind a load balancer

## Try it

Pick the change that touches your current build, read its source below, and list what you would need to update.

Sources: [Claude thinking docs](https://platform.claude.com/docs/en/build-with-claude/thinking), [1M context generally available](https://claude.com/blog/1m-context-ga), [Agent Skills donated to the Agentic AI Foundation](https://www.anthropic.com/news/donating-agent-skills-to-the-agentic-ai-foundation), [MCP 2026-07-28 specification release](https://blog.modelcontextprotocol.io/posts/2026-07-28/), [What's new with GitHub Copilot coding agent](https://github.blog/ai-and-ml/github-copilot/whats-new-with-github-copilot-coding-agent/)

---

Part 1: Concepts > Start here | Last checked: December 2026

Previous: [1.3 Anatomy of an AI app: from user request to answer](./01-03-anatomy-of-an-ai-app-from-user-request-to-answer.md) | Next: [1.5 How to read the diagrams in this guide](./01-05-how-to-read-the-diagrams-in-this-guide.md)

Related: [6.8 Agent skills: packaged instructions an agent loads when needed](../06-agents-and-tools/06-08-agent-skills-packaged-instructions-an-agent-loads-when-needed.md), [6.4 MCP: connecting tools to any model](../06-agents-and-tools/06-04-mcp-connecting-tools-to-any-model.md), [6.12 Background agents that run without you watching](../06-agents-and-tools/06-12-background-agents-that-run-without-you-watching.md)

Go deeper: [Agents and tool use](https://www.masterdexter.io/learn/agents-and-tool-use)
