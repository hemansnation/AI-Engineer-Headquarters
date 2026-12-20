# 7.3 Reading traces to find failures

How reading real traces shows you which failures to fix and which evals to write.

[DIAGRAM: a stack of traces read one by one, each getting a one-line note, the notes grouped into failure types with a count next to each, and the most common type turning into a new eval check.]

Before you write evals, you need to know how your app fails, and the most direct way to find out is to read real traces.

Open a sample of traces from real users, for example 50 to 100, read each one from input to answer, and write a short note on the first thing that went wrong.

Note the first problem, because later mistakes in the same request are often caused by it.

Then group the notes into failure types, like wrong document retrieved, instruction ignored, number made up or wrong tool called, and count how often each type appears.

This tells you where to spend your time, because a failure that appears in 30 traces matters more than one you imagined before launch.

Each frequent failure type becomes a pass or fail check you run on every new version, so your evals come from what your app does instead of a generic list of metrics.

[ADD: Himanshu's example of a failure type he found by reading traces in a build, and the check it turned into]

Read again after every major change, because a new prompt, model or data source brings new failure types.

## What breaks in production

- evals written for problems someone guessed instead of problems the traces show
- reading only the traces users flagged, so silent failures never get noticed
- traces read without someone who knows the domain, so fluent but wrong answers pass as correct

## Try it

Read 30 traces from your app, write one line per trace on the first thing that went wrong, and count your top 3 failure types.

---

Part 1: Concepts > Evals | Last checked: December 2026

Previous: [7.2 Traces: recording what happened on each request](./07-02-traces-recording-what-happened-on-each-request.md) | Next: [7.4 Pass or fail checks](./07-04-pass-or-fail-checks.md)

Related: [7.2 Traces: recording what happened on each request](./07-02-traces-recording-what-happened-on-each-request.md), [7.4 Pass or fail checks](./07-04-pass-or-fail-checks.md), [7.7 Building an eval set](./07-07-building-an-eval-set.md)

Go deeper: [Find failure modes in traces](https://www.masterdexter.io/learn/evals-and-reliability/find-failure-modes-in-traces)
