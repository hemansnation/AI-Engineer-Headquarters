# 10.5 Versioning data, prompts, indexes and models

Recording which version of each part produced an answer, so you can reproduce it and roll back.

[DIAGRAM: one release record linking the code commit, prompt version, model version, retrieval settings, an index version built from a dataset snapshot, and eval results, with every trace pointing to that release.]

In a normal app, the code version explains the behavior, but an AI answer also depends on the prompt, the model, the data in the index and the settings around them.

If any of these changes without a record, you can't explain why an answer changed or go back to the version that worked.

Keep prompts in version control or in a prompt registry with ids, not as text edited in a dashboard with no history.

Pin the model to a dated version where your provider offers one, and record it on every request.

Version the index as a build: which documents from which snapshot, with which parser, chunk size and embedding model, because changing the embedding model means embedding everything again.

Version your datasets and eval sets too, so a score from last month is compared on the same examples.

Then write these versions into every trace, so any answer can be traced back to the exact combination that produced it.

## What breaks in production

- answers got worse last week and nobody can tell whether the prompt, the model or the index changed
- embeddings from 2 different embedding models mixed in one index
- the code is rolled back but the index built for the new code stays

## Try it

Take one answer from your logs and check whether you can name the prompt version, model version and index version that produced it.

---

Part 1: Concepts > Data and feedback | Last checked: December 2026

Previous: [10.4 Synthetic data](./10-04-synthetic-data.md) | Next: [11.1 When to fine-tune](../11-changing-the-model/11-01-when-to-fine-tune.md)

Related: [3.7 Prompt versioning](../03-prompts-and-structured-output/03-07-prompt-versioning.md), [9.12 Rollouts and model upgrades](../09-production/09-12-rollouts-and-model-upgrades.md), [10.1 Data pipeline for an AI app](./10-01-data-pipeline-for-an-ai-app.md)

Go deeper: [Data versioning](https://www.masterdexter.io/learn/data-for-ai/data-versioning)
