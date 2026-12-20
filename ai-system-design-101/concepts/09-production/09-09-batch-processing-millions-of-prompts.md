# 9.9 Batch processing millions of prompts

Running the same LLM task over a large dataset when nobody is waiting for the answer.

[DIAGRAM: a dataset split into files of requests, each row with an id, sent to a provider batch API or to your own inference workers, with results matched back by id and failed rows collected for a retry.]

Some work has no user waiting for it, like classifying every product in a catalog, extracting fields from old contracts or writing descriptions overnight.

Sending these as normal real-time calls, one by one, runs into rate limits and costs more than it needs to.

Most large providers offer a batch API, where you upload a file of requests, the provider processes them within a time window, and you download the results at a lower price than real-time calls, so check your provider's docs for the window and the discount.

If you run open-weight models yourself, sending many requests to the same GPU together raises throughput, and inference servers like vLLM are built to batch requests this way.

Either way, give every row an id so you can match each result to its input, and expect some rows to fail or come back invalid.

Collect the failed rows, retry them, and check a sample of the results before you write them into a system other people use.

Before you run a million rows, run 100 and read the output, because a prompt mistake at that scale is expensive and slow to notice.

## What breaks in production

- results matched to the wrong rows because the code assumed they come back in order
- a few percent of rows with invalid JSON dropped silently
- the whole dataset run again because nobody recorded which rows had already finished

## Try it

Run 100 rows from your dataset through your provider's batch API, and count how many came back valid and matched to the right id.

---

Part 1: Concepts > Production | Last checked: December 2026

Previous: [9.8 Async job queue for long tasks](./09-08-async-job-queue-for-long-tasks.md) | Next: [9.10 Observability and tracing](./09-10-observability-and-tracing.md)

Related: [C27 Real-time vs batch inference](../../which-one-to-choose/27-real-time-vs-batch-inference.md), [P26 How Instacart's Maple runs millions of LLM prompts in batch](../../inside-real-ai-products/26-how-instacart-s-maple-runs-millions-of-llm-prompts-in-batch.md), [9.8 Async job queue for long tasks](./09-08-async-job-queue-for-long-tasks.md)

Go deeper: [Queues and batching](https://www.masterdexter.io/learn/ai-data-structures-and-algorithms/queues-and-batching)
