# 3.4 Structured output: getting JSON back

Making the model return data your code can parse, instead of text you have to search through.

[DIAGRAM: a JSON schema sent with the request, the model's response matching the schema, and the app parsing it into a typed object before using it.]

When your code needs to use the model's answer, ask for structured output, usually JSON that matches a schema with the fields and types you expect.

There are 3 levels of strictness:

- describe the format in the prompt, which works most of the time but can return broken JSON or a missing field
- turn on a JSON mode, which gives you valid JSON but doesn't guarantee it matches your schema
- use schema-based structured output, where the provider constrains generation so the output follows your JSON schema

Most major providers offer the third option for supported models, so check your provider's docs for which schema features it accepts.

Even with a valid structure the values can be wrong, so a date field can hold the wrong date, and that is why you still validate.

Keep schemas simple, give fields clear names and descriptions, and give the model a way to say a value wasn't found, like a nullable field, so it doesn't invent one.

Define the schema once in code, for example with Pydantic in Python or Zod in TypeScript, and use it both to request the output and to validate it.

## What breaks in production

- a required field that the source document doesn't have, so the model makes up a value
- a refusal or an error message returned where your code expects JSON
- a schema changed in code but not in the prompt, so old and new field names get mixed

## Try it

Take one place where you parse the model's text with string matching or regex and replace it with a schema and validation.

---

Part 1: Concepts > Prompts and structured output | Last checked: December 2026

Previous: [3.3 Few-shot examples](./03-03-few-shot-examples.md) | Next: [3.5 Function calling](./03-05-function-calling.md)

Related: [3.6 Validating model output](./03-06-validating-model-output.md), [3.5 Function calling](./03-05-function-calling.md), [12.2 Exact values pattern](../12-design-patterns/12-02-exact-values-pattern.md)

Go deeper: [Structured outputs and function calling](https://www.masterdexter.io/learn/llm-fundamentals/structured-outputs-and-function-calling)
