# 1.1 What is AI system design?

What you design when a model is one part of your system, and why the model call is only a small part of the work.

[DIAGRAM: a user request moving through the app into boxes for prompt, retrieval, model, tools, output checks and logging, with the model shown as one box among many.]

AI system design is deciding how all the parts around a model work together, so a user gets a correct answer at a cost and speed you can accept, and so you can see what happened when it goes wrong.

Calling an LLM API takes a few lines of code, but a production system also decides what context goes into each call, where that context comes from, what the model is allowed to do, how you check the output and what happens when the provider is slow or down.

For example, a support assistant over company documents needs ingestion and chunking, a search index, a prompt that uses the retrieved text, access rules so one customer never sees another customer's data, and evals that tell you whether a change made answers better or worse.

Each of these parts is a design decision with a trade-off between quality, latency, cost and risk.

Before you design any of it, check whether the problem needs a model at all, because if a script, a normal workflow or an existing product solves it, that is less software for you to build and maintain.

## What breaks in production

- a demo that works on 5 hand-picked questions and fails on the questions real users ask
- no logging of prompts and retrieved context, so nobody can explain a wrong answer
- an LLM added to a task that a rule or a database query could do exactly

## Try it

Write down one AI feature you are building, list every component between the user's request and the answer, and mark the ones you haven't designed yet.

---

Part 1: Concepts > Start here | Last checked: December 2026

Next: [1.2 AI system design vs classic system design](./01-02-ai-system-design-vs-classic-system-design.md)

Related: [1.3 Anatomy of an AI app: from user request to answer](./01-03-anatomy-of-an-ai-app-from-user-request-to-answer.md), [13.1 How to answer an AI system design question](../13-interview-corner/13-01-how-to-answer-an-ai-system-design-question.md), [C4 Workflow vs agent](../../which-one-to-choose/04-workflow-vs-agent.md)

Go deeper: [LLM systems architecture](https://www.masterdexter.io/learn/ai-system-design/llm-systems-architecture)
