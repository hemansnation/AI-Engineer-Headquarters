# P26 How Instacart's Maple runs millions of LLM prompts in batch

Source: [Instacart, Simplifying large-scale LLM processing across Instacart with Maple](https://company.instacart.com/tech-innovation/simplifying-large-scale-llm-processing-across-instacart-with-maple)

How Instacart built one shared service that turns a file of millions of prompts into provider batch jobs and returns the results.

[DIAGRAM: a team's CSV file and prompt going into Maple, split into batches stored in S3, sent through the AI Gateway to provider batch APIs, failed tasks resubmitted, and results merged back into one output file.]

## Problem

Instacart teams run LLM jobs with millions of calls for catalog and search work, real-time APIs hit rate limits at that volume, and the post says several teams were writing the same batch code themselves.

Batch APIs add their own work, since the post says each batch is limited to 50000 prompts or 200MB and has to be uploaded, monitored, downloaded and retried.

## What they built

1. a team gives Maple a CSV or Parquet file and a prompt, and gets back a file with each input row merged with its response
2. Maple splits the input into batches within provider limits and converts them to the provider's batch format
3. it uploads batches, watches their status, downloads results and resubmits failures with a rule per failure type, for example retrying expired tasks but retrying refusals only twice
4. requests go through Instacart's AI Gateway, which records spend per team, and Temporal keeps long jobs running through failures without losing finished work
5. inputs and outputs are kept in S3 as Parquet files

Instacart reports that Maple scaled to jobs of 10M+ prompts and can save up to 50% on LLM costs compared with real-time calls.

## What you can take from it

- if a job doesn't need its answers within seconds, send it through a batch API
- handle each failure type differently, because retrying a refusal usually gives the same refusal
- build the batch plumbing once as a shared service when more than one team needs it

---

Part 4: Inside real AI products | Last checked: December 2026

Previous: [P25 How Netflix uses one foundation model for recommendations](./25-how-netflix-uses-one-foundation-model-for-recommendations.md) | Next: [P27 How Instacart rebuilt search query understanding with LLMs](./27-how-instacart-rebuilt-search-query-understanding-with-llms.md)

Related: [9.9 Batch processing millions of prompts](../concepts/09-production/09-09-batch-processing-millions-of-prompts.md), [C27 Real-time vs batch inference](../which-one-to-choose/27-real-time-vs-batch-inference.md), [9.6 LLM gateway](../concepts/09-production/09-06-llm-gateway.md)

Go deeper: [Async job queue](https://www.masterdexter.io/learn/ai-system-design/patterns/async-job-queue)
