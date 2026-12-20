# 10.4 Synthetic data

Using an LLM to generate test or training data you don't have yet.

[DIAGRAM: a few real seed examples and a list of dimensions like user type, topic and difficulty going into an LLM that generates variations, then code checks and human review filtering them before they enter the eval set or the training set.]

When you start, you often don't have enough real examples to test your app, especially for rare cases like angry users, unusual questions or injection attempts.

Synthetic data is data an LLM generates for you, for example questions a user might ask about your documents or conversations with different kinds of customers.

It works best when you list the dimensions you want covered, like user type, topic and difficulty, and generate across combinations of them, because asking for 100 test questions usually gives you 100 similar ones.

Start from a few real examples, so the generated ones match how your users write.

Generated data carries the model's own blind spots and style, so review a sample by hand, remove duplicates and check that the expected answers are correct.

Treat it as a starting point and replace it with real production data as that comes in.

Synthetic data is also used to train smaller models, which is called distillation, and some providers' terms limit how their model outputs can be used for training, so read them first.

## What breaks in production

- generated questions reuse the exact wording of your documents, so retrieval looks better than it will on real users
- expected answers written by the model and never checked
- an eval set so easy that every version of your app passes it

## Try it

Generate 30 questions about your documents across 3 user types and 2 difficulty levels, and compare your app's results on them with its results on 30 real questions.

---

Part 1: Concepts > Data and feedback | Last checked: December 2026

Previous: [10.3 Data flywheel](./10-03-data-flywheel.md) | Next: [10.5 Versioning data, prompts, indexes and models](./10-05-versioning-data-prompts-indexes-and-models.md)

Related: [7.7 Building an eval set](../07-evals/07-07-building-an-eval-set.md), [7.11 Testing with simulated users](../07-evals/07-11-testing-with-simulated-users.md), [11.4 Distillation](../11-changing-the-model/11-04-distillation.md)

Go deeper: [Synthetic data](https://www.masterdexter.io/learn/data-for-ai/synthetic-data)
