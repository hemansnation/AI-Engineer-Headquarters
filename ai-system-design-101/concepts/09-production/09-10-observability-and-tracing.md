# 9.10 Observability and tracing

Recording what your AI app did on each request, so you can explain any answer it gave.

[DIAGRAM: one trace drawn as a tree of spans: the user request, retrieval with the returned chunk ids, the model call with prompt version, tokens and latency, a tool call with its input and result, and the final answer linked to user feedback.]

Normal monitoring tells you a request returned a success status in 3 seconds, but an AI answer can be wrong while every status code is green.

So you need to record what happened inside the request: what the user asked, which chunks retrieval returned, the exact prompt and its version, the model and its settings, every tool call with its input and result, the output, and the tokens, cost and latency of each step.

A trace groups all of these steps for one request, with each step as a span, so when a user reports a bad answer, you can open that request and see whether retrieval missed, the prompt was wrong or the model ignored the context.

Many teams send traces with OpenTelemetry, and there are tools built for LLM traces, but recording the right fields matters more than which tool you pick.

Traces hold user data, so mask PII where you can, control who can read them and decide how long you keep them.

Traces are also where your evals come from, because real failing requests become your test cases.

## What breaks in production

- only the final answer is logged, so you can't tell a retrieval miss from a generation mistake
- user feedback stored without the trace id, so a thumbs down can't be traced to the request
- full prompts with customer data readable by everyone in the company

## Try it

Pick one bad answer your app gave, and check whether your logs show you the exact prompt and retrieved chunks that produced it.

---

Part 1: Concepts > Production | Last checked: December 2026

Previous: [9.9 Batch processing millions of prompts](./09-09-batch-processing-millions-of-prompts.md) | Next: [9.11 Cost monitoring](./09-11-cost-monitoring.md)

Related: [7.2 Traces: recording what happened on each request](../07-evals/07-02-traces-recording-what-happened-on-each-request.md), [7.3 Reading traces to find failures](../07-evals/07-03-reading-traces-to-find-failures.md), [9.11 Cost monitoring](./09-11-cost-monitoring.md)

Go deeper: [Observability and tracing](https://www.masterdexter.io/learn/llmops/observability-and-tracing)
