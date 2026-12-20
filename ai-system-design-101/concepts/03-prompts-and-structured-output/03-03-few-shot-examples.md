# 3.3 Few-shot examples

Showing the model a few input and output examples, so it follows the format and the judgement you want.

[DIAGRAM: a prompt with instructions, 3 example input and output pairs, and the real input at the end, with the model's output matching the format of the examples.]

Few-shot prompting means putting a few examples of an input and its correct output in the prompt, so the model sees what you want instead of only reading a description of it.

Examples work well for format, tone and judgement calls that are hard to describe, like how to label an ambiguous support ticket.

The model copies patterns from your examples closely, including ones you didn't intend, so if every example is short, the answers will tend to be short too.

So pick examples that cover the real range of your inputs, including an edge case and a case where the correct output is to say there isn't enough information.

A few good examples, for example 3 to 5, are a reasonable start, and every example you add costs tokens on every request.

When you have many examples, you can retrieve the few most similar to the current input instead of sending the same fixed set every time.

Keep your examples separate from your eval set, otherwise your tests check the model on cases it has already seen the answers to.

## What breaks in production

- most examples share one label, so the model picks that label more often
- an example with a mistake in it that the model then repeats in production
- examples copied into the eval set, so scores look better than real performance

## Try it

Run your eval set with and without your few-shot examples and check which cases change.

---

Part 1: Concepts > Prompts and structured output | Last checked: December 2026

Previous: [3.2 Prompt templates and variables](./03-02-prompt-templates-and-variables.md) | Next: [3.4 Structured output: getting JSON back](./03-04-structured-output-getting-json-back.md)

Related: [3.2 Prompt templates and variables](./03-02-prompt-templates-and-variables.md), [7.7 Building an eval set](../07-evals/07-07-building-an-eval-set.md), [3.4 Structured output: getting JSON back](./03-04-structured-output-getting-json-back.md)

Go deeper: [Few-shot examples](https://www.masterdexter.io/learn/prompt-and-context-engineering/few-shot-examples)
