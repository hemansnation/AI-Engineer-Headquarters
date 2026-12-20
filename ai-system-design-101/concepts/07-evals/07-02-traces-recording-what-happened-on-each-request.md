# 7.2 Traces: recording what happened on each request

What a trace stores for each request, so you can see what your AI system did.

[DIAGRAM: one user request shown as a timeline of spans (input, retrieval with the chunks returned, the prompt sent to the model, a tool call and its result, the final output), with tokens, latency and cost on each span.]

A trace is the full record of one request through your system, from the user's input to the final answer.

It is made of spans, where each span is one step, like a retrieval, a model call or a tool call, with its input, output, time taken and tokens used.

A normal log tells you that a request failed or was slow, but a trace shows you the exact prompt the model received, the chunks retrieval returned and the arguments the agent passed to a tool, which is what you need to understand why the answer went wrong.

Record the prompt version, the model name and the settings with every trace, because when the answers change next week you need to know what else changed.

Store traces where you can search and filter them by user, feature and outcome, because the next step is reading them.

If you use OpenTelemetry, check whether your tracing tool supports its semantic conventions for generative AI, so your traces are not locked into one vendor's format.

Traces hold user data, so give them the same access control and retention rules as your database.

## What breaks in production

- traces that store only the final answer, so you can't tell whether retrieval or the model caused the mistake
- no prompt version on the trace, so a quality drop can't be linked to the change that caused it
- full user messages and documents kept in traces with no access control or retention limit

## Try it

Pick one wrong answer from your app and check whether your traces show the exact prompt, the retrieved context and every tool call for that request.

---

Part 1: Concepts > Evals | Last checked: December 2026

Previous: [7.1 Why benchmark scores don't tell you if your app works](./07-01-why-benchmark-scores-don-t-tell-you-if-your-app-works.md) | Next: [7.3 Reading traces to find failures](./07-03-reading-traces-to-find-failures.md)

Related: [7.3 Reading traces to find failures](./07-03-reading-traces-to-find-failures.md), [9.10 Observability and tracing](../09-production/09-10-observability-and-tracing.md), [7.9 Evaluating agents step by step](./07-09-evaluating-agents-step-by-step.md)

Go deeper: [What a trace records](https://www.masterdexter.io/learn/evals-and-reliability/what-a-trace-records)
