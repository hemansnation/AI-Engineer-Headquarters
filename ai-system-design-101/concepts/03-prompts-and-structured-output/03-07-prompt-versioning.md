# 3.7 Prompt versioning

Treating prompts like code, so you know which prompt produced which answer and can roll back a bad change.

[DIAGRAM: prompt versions v1, v2 and v3 in a repository, each linked to its eval results, with production pointing to v2 and v3 waiting for its eval to pass.]

A prompt change is a behaviour change, so a one-word edit can fix one case and break several others, and without versions you can't tell which edit did it.

Store prompts in version control or a prompt registry, not as strings scattered through the code or edited directly in a dashboard.

Give each prompt a version, and log that version with every request together with the model version, so you can match any answer to the exact prompt that produced it.

Before you ship a new version, run it against your eval set and compare the results with the current version.

Roll out a risky change to part of the traffic first, and keep the previous version ready so a rollback is a config change, not a code deploy.

A prompt is tested with one model, so when the model changes, treat it as a new version of the prompt too and run the evals again.

## What breaks in production

- a prompt edited in production to fix one complaint, which quietly breaks another use case
- logs that show the answer but not the prompt version that produced it
- a model upgrade shipped with the old prompt and no eval run

## Try it

Add a prompt version field to your request logs and check that you can find the exact prompt behind yesterday's worst answer.

---

Part 1: Concepts > Prompts and structured output | Last checked: December 2026

Previous: [3.6 Validating model output](./03-06-validating-model-output.md) | Next: [3.8 Prompt caching](./03-08-prompt-caching.md)

Related: [10.5 Versioning data, prompts, indexes and models](../10-data-and-feedback/10-05-versioning-data-prompts-indexes-and-models.md), [7.10 Evals in CI: blocking a bad release](../07-evals/07-10-evals-in-ci-blocking-a-bad-release.md), [9.12 Rollouts and model upgrades](../09-production/09-12-rollouts-and-model-upgrades.md)

Go deeper: [Prompt versioning](https://www.masterdexter.io/learn/prompt-and-context-engineering/prompt-versioning)
