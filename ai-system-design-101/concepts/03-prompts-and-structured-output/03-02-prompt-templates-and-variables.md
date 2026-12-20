# 3.2 Prompt templates and variables

Keeping prompts as templates with slots your code fills, instead of strings built all over the codebase.

[DIAGRAM: a prompt template with marked slots for the user's question, retrieved context and output format, a code step filling the slots, and the final prompt going to the model.]

A prompt template is a fixed text with named slots, like the user's question, the retrieved documents or the output format, and your code fills the slots for each request.

This keeps the prompt in one place where you can read, review and version it, instead of string pieces spread across functions.

It also separates instructions from data, which makes it clear which part came from you and which part came from a user or a document.

Wrap inserted content in clear delimiters, like XML-style tags or a labelled section, so the model knows where a document starts and ends, though this alone doesn't stop prompt injection.

Check variables before you fill them, because an empty search result, a very long document or a missing field changes what the model sees.

Keep templates in files or a prompt registry with versions, and log the template version and the filled variables with every request, so you can rebuild the exact prompt when an answer goes wrong.

## What breaks in production

- an empty retrieved-context slot, so the model answers from its own knowledge without saying so
- user input inserted without delimiters, so text from a document reads like an instruction
- the same prompt copied into 3 files and edited in only one of them

## Try it

Move one prompt that is built inline in your code into a template file and log its version with each request.

---

Part 1: Concepts > Prompts and structured output | Last checked: December 2026

Previous: [3.1 System prompt and user prompt](./03-01-system-prompt-and-user-prompt.md) | Next: [3.3 Few-shot examples](./03-03-few-shot-examples.md)

Related: [3.7 Prompt versioning](./03-07-prompt-versioning.md), [3.1 System prompt and user prompt](./03-01-system-prompt-and-user-prompt.md), [8.5 Prompt injection: direct and indirect](../08-guardrails-and-security/08-05-prompt-injection-direct-and-indirect.md)

Go deeper: [Production prompting](https://www.masterdexter.io/learn/prompt-and-context-engineering/production-prompting)
