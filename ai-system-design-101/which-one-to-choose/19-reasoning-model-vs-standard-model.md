# C19 Reasoning model vs standard model

Whether the task is worth the extra time and tokens a model spends thinking before it answers.

[DIAGRAM: A standard model answering a question directly, next to a reasoning model producing a block of thinking tokens first and then the final answer, with a longer time bar.]

A reasoning model spends extra tokens thinking before it gives the final answer, which helps on problems with several steps, like math, planning, debugging and complex tool use.

A standard model answers directly, so it is faster and uses fewer tokens, and it does well on tasks that don't need many steps, like extraction, classification, rewriting and short answers.

Thinking tokens add latency and most providers bill them, so a reasoning model on a simple task costs more without making the answer better (check your provider's docs for how thinking is billed and whether you can set a thinking budget or effort level).

## How they differ

| | Reasoning model | Standard model |
|---|---|---|
| Latency | higher, it thinks first | lower |
| Tokens per answer | more, thinking included | fewer |
| Good at | multi-step problems | direct, well-defined tasks |

## Pick a reasoning model when

- a standard model fails your evals on questions that need several steps
- a correct answer is worth a longer wait, like a code fix or an analysis
- it is the planning step of an agent, where one wrong plan wastes every step after it

## Pick a standard model when

- a user is waiting on a live response
- the task is simple and runs at high volume
- a standard model already passes your evals

## You can use both

A router can send hard requests to a reasoning model and everything else to a standard model, so you pay for thinking only where it changes the answer.

---

Part 3: Which one to choose | Last checked: December 2026

Previous: [C18 Open-weight vs closed models](./18-open-weight-vs-closed-models.md) | Next: [C20 Small model vs large model](./20-small-model-vs-large-model.md)

Related: [U6 How reasoning models spend extra time thinking](../under-the-hood/06-how-reasoning-models-spend-extra-time-thinking.md), [9.5 Model routing](../concepts/09-production/09-05-model-routing.md), [C20 Small model vs large model](./20-small-model-vs-large-model.md)

Go deeper: [Reasoning models](https://www.masterdexter.io/learn/llm-fundamentals/reasoning-models)
