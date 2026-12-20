# 1.3 Anatomy of an AI app: from user request to answer

The steps a request passes through in a typical AI app, so you know where to look when an answer is wrong.

[DIAGRAM: a numbered left-to-right flow from user request to input checks, context building (history, retrieval, tool definitions), model call, tool call loop, output validation and the streamed answer, with a trace store underneath collecting every step.]

A request in an AI app goes through more steps than one model call, and each step is a place where quality, cost or latency can go wrong.

A typical flow looks like this:

1. the app receives the user's message and checks who the user is
2. input checks catch abuse, very long input or data that shouldn't go to the model
3. the app builds the context: system prompt, recent chat history, retrieved documents and tool definitions
4. the model generates a response, which can be text or a request to call a tool
5. if it asks for a tool, your code runs the tool and sends the result back for another model call
6. the output is validated, for example against a schema or for leaked data
7. the answer is streamed to the user and every step is written to a trace

Not every app has every step, so a simple summarizer might skip retrieval and tools completely.

When an answer is wrong, the trace lets you check whether the problem came from the retrieved context, the prompt, a tool result or the model itself.

## What breaks in production

- a wrong answer caused by retrieval, while the team keeps rewriting the prompt
- a tool loop with no limit, so one request makes 20 model calls
- validation only on the happy path, so a malformed response reaches the user

## Try it

Follow one real request through your app and write down each step with how long it took and how many tokens it used.

---

Part 1: Concepts > Start here | Last checked: December 2026

Previous: [1.2 AI system design vs classic system design](./01-02-ai-system-design-vs-classic-system-design.md) | Next: [1.4 What changed in AI systems in 2026](./01-04-what-changed-in-ai-systems-in-2026.md)

Related: [U2 How a chat assistant answers your message, from send to streamed reply](../../under-the-hood/02-how-a-chat-assistant-answers-your-message-from-send-to-streamed-reply.md), [7.2 Traces: recording what happened on each request](../07-evals/07-02-traces-recording-what-happened-on-each-request.md), [4.1 Context engineering: what goes into each call](../04-context-and-memory/04-01-context-engineering-what-goes-into-each-call.md)

Go deeper: [LLM inference pipeline](https://www.masterdexter.io/learn/ai-system-design/llm-inference-pipeline)
