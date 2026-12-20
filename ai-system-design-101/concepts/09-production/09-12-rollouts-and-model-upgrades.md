# 9.12 Rollouts and model upgrades

How to change the model or the prompt in production without breaking what already works.

[DIAGRAM: a new model or prompt version passing offline evals, then running in shadow mode on real traffic, then serving a small share of users, then everyone, with a rollback switch at each stage and metrics compared against the old version.]

Changing the model or the prompt is a release even when no code changes, because the answers your users get will change.

A newer model can be better on average and still worse on your task, for example by changing the output format your parser expects or writing longer answers that cost more.

Providers also retire old model versions, so upgrades will happen, and pinning a dated model version, where your provider offers one, lets you choose when.

Start with your eval set, and compare the old and new versions on the same examples.

Then roll out in steps: shadow mode, where the new version runs on real traffic but users still see the old answers, then a small share of users, then everyone.

At each step, compare quality, latency, cost and user feedback with the old version, and keep a config switch that sends traffic back to the old version in seconds.

Release the prompt and the model version together, because a prompt tuned for one model may not work the same on another.

## What breaks in production

- a model alias that points to a newer model without any deploy on your side, so behavior changes overnight
- the new model passes evals but writes longer answers, and the bill grows
- no rollback because the old prompt was overwritten

## Try it

Run your eval set on your current model and on the version you would move to next, and list every example where the answer changed.

---

Part 1: Concepts > Production | Last checked: December 2026

Previous: [9.11 Cost monitoring](./09-11-cost-monitoring.md) | Next: [9.13 Incident response](./09-13-incident-response.md)

Related: [7.10 Evals in CI: blocking a bad release](../07-evals/07-10-evals-in-ci-blocking-a-bad-release.md), [C25 Offline evals vs online evals](../../which-one-to-choose/25-offline-evals-vs-online-evals.md), [10.5 Versioning data, prompts, indexes and models](../10-data-and-feedback/10-05-versioning-data-prompts-indexes-and-models.md)

Go deeper: [Rollouts and model upgrades](https://www.masterdexter.io/learn/llmops/rollouts-and-model-upgrades)
