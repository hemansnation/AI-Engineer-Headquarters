# 9.8 Async job queue for long tasks

Running AI work that takes minutes without holding a web request open.

[DIAGRAM: the API receiving a request, writing a job to a queue and returning a job id, workers taking jobs from the queue, calling the model and tools and saving progress, and the client checking a status endpoint until the result is ready.]

A web request is expected to finish in seconds, but a summary of a 200-page document, a research agent or a long extraction can take minutes.

If you run that work inside the request, the browser, a proxy or the load balancer times out, the user tries again, and the same expensive job starts twice.

With an async job queue, the API saves the job, puts it on a queue and returns a job id right away.

Workers take jobs from the queue, make the model and tool calls, and write progress and the result to a database.

The user follows progress through a status endpoint or gets a notification when the job is done.

The queue also controls how many jobs run at the same time, so a spike in users doesn't push you past your provider's rate limits.

Long jobs fail halfway, so save progress after each step and make each step safe to run twice, which lets a retry continue from where it stopped instead of starting over.

## What breaks in production

- a worker crashes and the job shows as running forever
- a job retried after it had partly finished sends the same email twice
- no limit on the queue, so new jobs wait hours behind a backlog

## Try it

Move the slowest AI request in your app to a background worker with a job id and a status endpoint, then stop the worker halfway and check what happens to the job.

---

Part 1: Concepts > Production | Last checked: December 2026

Previous: [9.7 Fallback chain](./09-07-fallback-chain.md) | Next: [9.9 Batch processing millions of prompts](./09-09-batch-processing-millions-of-prompts.md)

Related: [C28 Sync request vs async job for agents](../../which-one-to-choose/28-sync-request-vs-async-job-for-agents.md), [6.12 Background agents that run without you watching](../06-agents-and-tools/06-12-background-agents-that-run-without-you-watching.md), [9.9 Batch processing millions of prompts](./09-09-batch-processing-millions-of-prompts.md)

Go deeper: [Async job queue](https://www.masterdexter.io/learn/ai-system-design/patterns/async-job-queue)
