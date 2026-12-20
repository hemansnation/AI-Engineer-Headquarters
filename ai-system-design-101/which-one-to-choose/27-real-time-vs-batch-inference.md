# C27 Real-time vs batch inference

Whether someone is waiting for the answer or the work can run as a job.

[DIAGRAM: A user request going to a model and back within seconds, next to a file of a million inputs submitted as one job that returns a results file hours later.]

Real-time inference answers a request while a user or another system waits, so latency matters and you need capacity for your peak traffic.

Batch inference processes a large set of inputs as one job, like classifying a million product descriptions overnight, so throughput and cost matter more than how fast each single answer arrives.

Many providers offer a batch API at a lower price than real-time calls, with results returned within a time window instead of seconds, so check your provider's docs for the discount and the window.

## How they differ

| | Real-time | Batch |
|---|---|---|
| Someone waiting | yes | no |
| Optimize for | latency | throughput and cost |
| Failure handling | retry or fall back now | retry failed items within the job |
| Capacity | sized for peak traffic | can use spare or cheaper capacity |

## Pick real-time when

- the answer goes to a user in a chat, a copilot or any interface
- the next action depends on the result right away

## Pick batch when

- you are backfilling data, enriching a catalogue, embedding a corpus or running offline evals
- the results can wait for hours

---

Part 3: Which one to choose | Last checked: December 2026

Previous: [C26 Exact cache vs semantic cache](./26-exact-cache-vs-semantic-cache.md) | Next: [C28 Sync request vs async job for agents](./28-sync-request-vs-async-job-for-agents.md)

Related: [9.9 Batch processing millions of prompts](../concepts/09-production/09-09-batch-processing-millions-of-prompts.md), [P26 How Instacart's Maple runs millions of LLM prompts in batch](../inside-real-ai-products/26-how-instacart-s-maple-runs-millions-of-llm-prompts-in-batch.md), [9.2 Latency: where the time goes](../concepts/09-production/09-02-latency-where-the-time-goes.md)

Go deeper: [Queues and batching](https://www.masterdexter.io/learn/ai-data-structures-and-algorithms/queues-and-batching)
