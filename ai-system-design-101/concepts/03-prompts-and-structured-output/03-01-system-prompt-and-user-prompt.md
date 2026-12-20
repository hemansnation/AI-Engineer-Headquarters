# 3.1 System prompt and user prompt

What goes in the system prompt, what goes in the user message, and why the split matters.

[DIAGRAM: a request with 3 layers: the system prompt written by the developer at the top, the conversation history in the middle, and the user's latest message with retrieved context at the bottom.]

The system prompt is the part you write as the developer, and it tells the model its role, the rules it follows, the format of its answers and what it should refuse.

The user prompt is the message from the user, plus anything your app adds for that turn, like retrieved documents or tool results.

Most models give the system prompt more weight than a user message, but that isn't a security boundary, so a user can still talk the model out of a rule.

Keep the system prompt stable across requests and put what changes per request, like the question and the retrieved context, in the user message, which also helps prompt caching because the stable part comes first.

Write the system prompt like instructions for a new colleague: the task, the context they need, what a good answer looks like and what to do when information is missing.

Never put secrets in the system prompt, like API keys or internal data a user shouldn't see, because users can often get the model to repeat it.

Enforce permissions and limits in your code, not only in the prompt.

## What breaks in production

- a rule like never discussing pricing that a user gets around with a role-play request
- an API key or an internal URL in the system prompt, repeated back to a user
- the system prompt edited directly in production with no record of what changed

## Try it

Ask your own app to repeat its instructions and to ignore its rules, and check what leaks.

---

Part 1: Concepts > Prompts and structured output | Last checked: December 2026

Previous: [2.10 Multimodal input: images, audio and PDFs](../02-llm-calls/02-10-multimodal-input-images-audio-and-pdfs.md) | Next: [3.2 Prompt templates and variables](./03-02-prompt-templates-and-variables.md)

Related: [3.7 Prompt versioning](./03-07-prompt-versioning.md), [8.5 Prompt injection: direct and indirect](../08-guardrails-and-security/08-05-prompt-injection-direct-and-indirect.md), [3.8 Prompt caching](./03-08-prompt-caching.md)

Go deeper: [System prompts](https://www.masterdexter.io/learn/prompt-and-context-engineering/system-prompts)
