# C28 Sync request vs async job for agents

Whether the agent's result comes back in the same response or later through a job.

[DIAGRAM: A client holding one open HTTP request while an agent runs, next to a client that gets a job ID, a queue that hands the job to a worker running the agent, and a status endpoint the client checks until the result is ready.]

A sync request keeps the HTTP connection open while the agent works and returns the result in the same response, which is simple when the work finishes in seconds.

An async job returns a job ID right away and puts the work on a queue, a worker runs the agent, and the client checks the status or gets a webhook or notification when it is done.

An agent with many tool calls can run for minutes, and a sync request then hits timeouts at the load balancer or client, loses the work when the connection drops, and holds a server connection for the whole run.

## How they differ

| | Sync request | Async job |
|---|---|---|
| Response | the result | a job ID, then the result later |
| Long runs | hit timeouts | no problem |
| Failure recovery | the client retries the whole run | the worker retries, with state saved per step |
| Parts to run | the API | the API, a queue, workers and a job status store |

## Pick a sync request when

- the agent usually finishes in a few seconds, like one or two tool calls
- the user is watching and you stream progress as it happens

## Pick an async job when

- runs take minutes
- the work has to survive restarts and be retried safely
- the user can leave and come back for the result, like a research report or a coding task

---

Part 3: Which one to choose | Last checked: December 2026

Previous: [C27 Real-time vs batch inference](./27-real-time-vs-batch-inference.md) | Next: [C29 Coding agent in your editor vs background coding agent](./29-coding-agent-in-your-editor-vs-background-coding-agent.md)

Related: [9.8 Async job queue for long tasks](../concepts/09-production/09-08-async-job-queue-for-long-tasks.md), [6.12 Background agents that run without you watching](../concepts/06-agents-and-tools/06-12-background-agents-that-run-without-you-watching.md), [C29 Coding agent in your editor vs background coding agent](./29-coding-agent-in-your-editor-vs-background-coding-agent.md)

Go deeper: [Async job queue](https://www.masterdexter.io/learn/ai-system-design/patterns/async-job-queue)
