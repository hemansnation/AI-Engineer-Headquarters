# 7.11 Testing with simulated users

How a model playing a user can test conversations with many turns before real users do.

[DIAGRAM: a simulated user model with a persona and a goal talking to your assistant for several turns, the conversation saved as a trace, and checks run at the end on whether the goal was reached and the rules were followed.]

Some failures only appear across several turns, like the assistant forgetting what the user said earlier, asking the same question twice or giving up before the task is done.

A test with one input and one output can't catch these, so you use a second model to play the user.

You give the simulated user a persona and a goal, for example a customer who wants to change a delivery address but only shares the order number when asked, and let it talk with your assistant until the goal is reached or a turn limit is hit.

Then you run checks on the whole conversation: was the goal reached, were the rules followed in every turn, and how many turns did it take.

Base the personas and goals on real conversations from your traces, because a simulated user tends to be clearer and more cooperative than real users.

Read a sample of the simulated conversations yourself, because the simulator can drift out of its persona or end the conversation too early.

Simulated users help you test before launch and after changes, but they don't replace reading real conversations.

## What breaks in production

- a simulated user that gives every detail in the first message, so the conversation is never hard
- no turn limit, so two models talk in a loop and the test bill keeps growing
- checks only on the last message, missing a wrong promise the assistant made in turn 3

## Try it

Write 5 personas from real support conversations, run each one against your assistant 3 times, and read every conversation where the goal wasn't reached.

---

Part 1: Concepts > Evals | Last checked: December 2026

Previous: [7.10 Evals in CI: blocking a bad release](./07-10-evals-in-ci-blocking-a-bad-release.md) | Next: [8.1 What guardrails are](../08-guardrails-and-security/08-01-what-guardrails-are.md)

Related: [7.7 Building an eval set](./07-07-building-an-eval-set.md), [7.10 Evals in CI: blocking a bad release](./07-10-evals-in-ci-blocking-a-bad-release.md), [P13 How DoorDash tests its chatbot with a simulator](../../inside-real-ai-products/13-how-doordash-tests-its-chatbot-with-a-simulator.md)

Go deeper: [Multi-turn evals](https://www.masterdexter.io/learn/evals-and-reliability/multi-turn-evals)
