# 7.1 Why benchmark scores don't tell you if your app works

Why a model's public score says little about how your own app answers your own users.

[DIAGRAM: a public benchmark of general questions scoring the model on its own, next to your app (system prompt, retrieved documents, tools, output format) answering your users' real questions, with no arrow connecting the two scores.]

A benchmark measures a model on a fixed set of public tasks, like exam questions or coding problems, with the model working on its own.

Your app is not the model on its own, it is your system prompt, your retrieved documents, your tools and your output format wrapped around the model, answering the questions your users ask.

So a model with a higher benchmark score can still give worse answers in your app, because the benchmark never saw your data, your instructions or the mistakes that matter to your users.

Public benchmark questions can also end up in training data, which means a high score may partly reflect that the model has seen similar questions before.

Use benchmarks to make a shortlist of models worth trying.

Then decide with your own evals: real requests from your app, pass or fail checks for what your users need, and traces you read to see why a request failed.

A model upgrade is the same decision, so you run the same evals before you switch.

## What breaks in production

- switching to a model with a higher leaderboard score and finding that it ignores your output format
- choosing a model for its reasoning benchmark when your app mostly needs short answers from your own documents
- no eval set of your own, so every model choice is a guess

## Try it

Take 20 real requests from your app, run them through your current model and one with a higher benchmark score, and count which one passes more of your own checks.

---

Part 1: Concepts > Evals | Last checked: December 2026

Previous: [6.14 Voice agents](../06-agents-and-tools/06-14-voice-agents.md) | Next: [7.2 Traces: recording what happened on each request](./07-02-traces-recording-what-happened-on-each-request.md)

Related: [7.3 Reading traces to find failures](./07-03-reading-traces-to-find-failures.md), [7.7 Building an eval set](./07-07-building-an-eval-set.md), [2.9 Choosing a model: large, small, reasoning, open-weight](../02-llm-calls/02-09-choosing-a-model-large-small-reasoning-open-weight.md)

Go deeper: [Benchmarks vs product evals](https://www.masterdexter.io/learn/evals-and-reliability/benchmarks-vs-product-evals)
