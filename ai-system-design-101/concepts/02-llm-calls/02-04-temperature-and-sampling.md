# 2.4 Temperature and sampling

How the model picks each next token, and what temperature and top-p change about that choice.

[DIAGRAM: a list of candidate next tokens with their probabilities, shown twice: at low temperature one token clearly dominates, at high temperature the probabilities are flatter.]

At each step, the model gives a probability to every possible next token, and sampling is how one of them gets picked.

Temperature changes how spread out those probabilities are, so a low temperature makes the most likely token win almost every time and a high temperature gives less likely tokens more chances.

Top-p limits the choice to the smallest set of tokens whose probabilities add up to p, so with a top-p of 0.9 the model only picks from the tokens that cover 90% of the probability.

For extraction, classification and anything with a fixed format, a low temperature usually gives more consistent output.

For brainstorming or writing variations, a higher temperature gives you more variety.

Most providers suggest changing either temperature or top-p, not both, and some reasoning models don't accept these settings at all, so check your provider's docs.

Even at temperature 0 the output isn't guaranteed to be identical every time, and page 2.5 explains why.

## What breaks in production

- a high temperature on a JSON extraction task, so the format breaks on some requests
- a temperature tuned for one model copied to another model where it behaves differently
- a request rejected because the reasoning model you switched to doesn't accept the temperature setting

## Try it

Run the same prompt 10 times at 2 different temperatures and compare how much the outputs differ for your task.

---

Part 1: Concepts > LLM calls | Last checked: December 2026

Previous: [2.3 Context window: what the model can see](./02-03-context-window-what-the-model-can-see.md) | Next: [2.5 Why the same prompt gives different answers](./02-05-why-the-same-prompt-gives-different-answers.md)

Related: [U1 How an LLM picks the next token](../../under-the-hood/01-how-an-llm-picks-the-next-token.md), [2.5 Why the same prompt gives different answers](./02-05-why-the-same-prompt-gives-different-answers.md), [3.4 Structured output: getting JSON back](../03-prompts-and-structured-output/03-04-structured-output-getting-json-back.md)

Go deeper: [Sampling, temperature and top-p](https://www.masterdexter.io/learn/llm-fundamentals/sampling-temperature-top-p)
