# 10.2 Collecting user feedback

Getting signals from users that tell you which answers worked and which didn't.

[DIAGRAM: an answer in the interface with thumbs up and down, a short reason list and a comment box, plus actions like copy, retry, edit and ask for a human, all stored against the trace id of the request.]

Users rarely tell you when an answer is wrong unless you make it easy, and even then most of them won't.

Explicit feedback is what the user tells you directly, like a thumbs up or down, a rating or a short comment.

Implicit feedback is what the user does, like copying the answer, asking the same question again, editing a draft before sending it or asking for a human.

You get implicit signals from far more users, but each one means less on its own, because a user can copy an answer to paste it into a complaint.

Store every signal with the trace id of the request, because a thumbs down only helps when you can open the exact prompt, context and output behind it.

A short list of reasons after a thumbs down, like wrong, incomplete or out of date, tells you more than a rating alone.

Read the negative feedback on a regular schedule, and turn the clear failures into eval cases.

## What breaks in production

- feedback saved without the trace id, so nobody can see what produced the bad answer
- only frustrated users click the buttons, so the ratings say little about overall quality
- a feedback button that collects months of data nobody reads

## Try it

Add a thumbs down with 3 reason options to one AI feature, link it to the trace id, and read every report for 2 weeks.

---

Part 1: Concepts > Data and feedback | Last checked: December 2026

Previous: [10.1 Data pipeline for an AI app](./10-01-data-pipeline-for-an-ai-app.md) | Next: [10.3 Data flywheel](./10-03-data-flywheel.md)

Related: [10.3 Data flywheel](./10-03-data-flywheel.md), [7.7 Building an eval set](../07-evals/07-07-building-an-eval-set.md), [9.10 Observability and tracing](../09-production/09-10-observability-and-tracing.md)

Go deeper: [Feedback collection](https://www.masterdexter.io/learn/data-for-ai/feedback-collection)
