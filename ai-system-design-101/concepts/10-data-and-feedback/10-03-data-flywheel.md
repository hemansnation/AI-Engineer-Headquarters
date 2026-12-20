# 10.3 Data flywheel

Using what happens in production to make your AI system better over time.

[DIAGRAM: a loop: users use the app, traces and feedback are collected, a person reviews and labels failures, the labeled cases become eval cases and fixes to prompts, retrieval or the model, and the improved app gets more use.]

A data flywheel is a loop where real usage produces data, that data shows you what to fix, and each fix makes the product better, so it gets more use and more data.

It starts with traces and user feedback, then a person reviews the failing requests and labels what went wrong.

Those labeled cases become eval examples, so every change is checked against real failures instead of examples you made up.

They can also lead to better few-shot examples, retrieval fixes or missing documents, and once you have enough labeled data, to fine-tuning a smaller model for the task.

The loop doesn't run by itself, because someone has to review the data, decide what to fix and check that the fix worked, and most of the value comes from that review.

Before you use user conversations for evals or training, check what your privacy policy and your customer contracts allow.

## What breaks in production

- months of traces collected and nobody reviewing them
- fine-tuning on production outputs that still contain the model's own mistakes
- training on customer data that the contract doesn't allow you to use

## Try it

Every week, pick 20 failing or thumbs-down requests, label what went wrong, and add the clear ones to your eval set.

---

Part 1: Concepts > Data and feedback | Last checked: December 2026

Previous: [10.2 Collecting user feedback](./10-02-collecting-user-feedback.md) | Next: [10.4 Synthetic data](./10-04-synthetic-data.md)

Related: [10.2 Collecting user feedback](./10-02-collecting-user-feedback.md), [7.7 Building an eval set](../07-evals/07-07-building-an-eval-set.md), [11.1 When to fine-tune](../11-changing-the-model/11-01-when-to-fine-tune.md)

Go deeper: [Data flywheels](https://www.masterdexter.io/learn/llmops/data-flywheels)
