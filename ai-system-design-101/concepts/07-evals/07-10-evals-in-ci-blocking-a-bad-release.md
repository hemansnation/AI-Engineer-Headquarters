# 7.10 Evals in CI: blocking a bad release

How to run your evals on every change and stop a release that makes things worse.

[DIAGRAM: a pull request that changes a prompt or model going into CI, which runs code checks and the eval set, compares pass rates with the current production version, and either allows the merge or blocks it with the failed cases listed.]

A prompt edit, a new model version or a chunking change can fix one problem and quietly break another, and you won't see it unless every change runs against the same evals.

So keep prompts, model names and retrieval settings in your repo like code, and run your eval set in CI whenever any of them change.

Fast and cheap checks, like output format and other code checks, can run on every pull request.

Slower checks, like LLM judges over the full eval set, can run before a release or on a schedule.

Compare each check's pass rate with the current production version, and block the release when a check drops below a threshold you set or when an important case that passed before now fails.

Model outputs vary between runs, so a small drop can be noise, which is why you set thresholds with some margin and read the cases that changed instead of trusting one number.

CI only catches what your eval set covers, so you still watch production after the release.

## What breaks in production

- a prompt edited directly in production, so CI never ran on it
- a threshold so strict that normal variation blocks every pull request and the team learns to ignore it
- a blocked release that shows only a percentage and not the cases that failed

## Try it

Add a CI step that runs your 20 most important eval cases whenever a prompt file changes and lists every case that went from pass to fail.

---

Part 1: Concepts > Evals | Last checked: December 2026

Previous: [7.9 Evaluating agents step by step](./07-09-evaluating-agents-step-by-step.md) | Next: [7.11 Testing with simulated users](./07-11-testing-with-simulated-users.md)

Related: [9.12 Rollouts and model upgrades](../09-production/09-12-rollouts-and-model-upgrades.md), [3.7 Prompt versioning](../03-prompts-and-structured-output/03-07-prompt-versioning.md), [C25 Offline evals vs online evals](../../which-one-to-choose/25-offline-evals-vs-online-evals.md)

Go deeper: [CI gates and production monitoring](https://www.masterdexter.io/learn/evals-and-reliability/ci-gates-and-production-monitoring)
