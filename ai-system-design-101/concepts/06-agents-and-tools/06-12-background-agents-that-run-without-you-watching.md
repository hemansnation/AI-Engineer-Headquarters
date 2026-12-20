# 6.12 Background agents that run without you watching

How to run an agent as a job that starts on its own, works for minutes or hours, and reports back.

[DIAGRAM: a trigger (a schedule, a webhook or a ticket) putting a job on a queue, a worker running the agent in a sandbox and saving state after each step, and the result arriving as a pull request or a message for a person to review.]

A background agent isn't tied to a chat window, it starts from a schedule, a webhook or a ticket and works while nobody watches, like a coding agent that picks up an issue and opens a pull request.

A run can take longer than any HTTP request should stay open, so it runs as a job on a queue, and the user gets a job ID and a notification when the work is done.

Save state after every step, so a crash or a deploy resumes the run instead of starting it over.

Nobody is there to stop a wrong action, so give the agent only the permissions this job needs, run it in a sandbox, and put its output where a person reviews it before it takes effect, like a pull request or a draft.

Log every step with its tool calls and results, because when something goes wrong, the trace is the only way to find out what the agent did.

## What breaks in production

- an agent with production credentials that changes data nobody asked it to change
- a run that fails at night with no alert, so the work is silently missing in the morning
- 2 runs triggered by the same event, both working on the same task

## Try it

For one task you already run with an agent, write down what triggers it, where its result goes for review and what happens if it crashes halfway, and fix the first gap you find.

---

Part 1: Concepts > Agents and tools | Last checked: December 2026

Previous: [6.11 When a tool fails: retries and recovery](./06-11-when-a-tool-fails-retries-and-recovery.md) | Next: [6.13 Browser and computer-use agents](./06-13-browser-and-computer-use-agents.md)

Related: [C28 Sync request vs async job for agents](../../which-one-to-choose/28-sync-request-vs-async-job-for-agents.md), [9.8 Async job queue for long tasks](../09-production/09-08-async-job-queue-for-long-tasks.md), [P22 How Spotify's background coding agent Honk opens pull requests](../../inside-real-ai-products/22-how-spotify-s-background-coding-agent-honk-opens-pull-requests.md)

Go deeper: [Async job queue](https://www.masterdexter.io/learn/ai-system-design/patterns/async-job-queue)
