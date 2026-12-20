# C29 Coding agent in your editor vs background coding agent

Whether you work with a coding agent step by step or hand it a task and review the result.

[DIAGRAM: A developer and an agent sharing one editor and terminal on a laptop, next to several background agents each in its own sandbox, each ending with a pull request and a CI check.]

A coding agent in your editor works on your machine while you watch, reading files, proposing edits and running commands in your terminal, and you review each change as it happens.

A background coding agent runs on its own in a separate environment, like a cloud sandbox or a CI runner, takes a task such as an issue, and comes back with a branch or a pull request for you to review.

The editor agent keeps you in the loop on every step, and the background agent lets you hand off several tasks at once, but you only see its work at the end, so the task and the tests must define what done means.

## How they differ

| | In your editor | Background |
|---|---|---|
| Where it runs | your machine, your checkout | a separate sandbox |
| Your attention | watching and steering | review at the end |
| Parallel tasks | usually one at a time | many at once |
| Main check | your eyes on each change | tests and CI on the pull request |

## Pick an editor agent when

- you are exploring unfamiliar code or the design is still unclear
- the task needs your judgment at several steps, like debugging

## Pick a background agent when

- the task is well defined with a clear finish, like fixing a failing test, upgrading a dependency or a migration across many files
- your repo has tests that can check the work without you

## You can use both

Plan and explore in the editor, then hand the repeated, well-defined parts to background agents and review their pull requests like any other change.

---

Part 3: Which one to choose | Last checked: December 2026

Previous: [C28 Sync request vs async job for agents](./28-sync-request-vs-async-job-for-agents.md) | Next: [C30 Chatbot vs copilot vs agent](./30-chatbot-vs-copilot-vs-agent.md)

Related: [U15 How a coding agent reads a repo, edits code and runs tests](../under-the-hood/15-how-a-coding-agent-reads-a-repo-edits-code-and-runs-tests.md), [6.12 Background agents that run without you watching](../concepts/06-agents-and-tools/06-12-background-agents-that-run-without-you-watching.md), [P22 How Spotify's background coding agent Honk opens pull requests](../inside-real-ai-products/22-how-spotify-s-background-coding-agent-honk-opens-pull-requests.md)

Go deeper: [Coding agents](https://www.masterdexter.io/learn/agents-and-tool-use/coding-agents)
