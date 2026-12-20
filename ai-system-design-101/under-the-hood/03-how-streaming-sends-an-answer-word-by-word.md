# U3 How streaming sends an answer word by word

How tokens travel from the model to your screen before the full answer is ready.

[DIAGRAM: the model generating tokens one by one, the API sending each as a server-sent event over one open HTTP connection, the app server reading the events and forwarding them, and the browser adding text to the message as it arrives.]

You are following a streamed response, which most LLM APIs send as server-sent events (SSE) over one HTTP response that stays open.

## Step by step

1. your code sends the request with streaming turned on (the flag name depends on the provider)
2. as the model generates, the API sends small events, each holding a delta of a few characters or tokens
3. tool calls stream too, with their JSON arguments arriving in pieces that you join before parsing
4. your server reads each event, adds the delta to the full text and forwards it to the browser over SSE or a WebSocket
5. the browser appends each piece to the message on screen
6. a final event carries the stop reason, often with token usage, and the stream closes

## Why it matters

Streaming doesn't make the whole answer faster, it makes the first words appear sooner, and that time to first token is what the user feels as speed.

You only have the full text after the last event, so anything that needs the whole answer, like JSON parsing or an output guardrail, has to wait for the end or work on partial text.

## What breaks in production

- a proxy or load balancer that buffers the response, so the user gets the whole answer at once at the end
- parsing tool call arguments before the last piece arrives, which gives invalid JSON
- a stream that breaks midway while the app shows half an answer as if it were complete

---

Part 2: Under the hood | Last checked: December 2026

Previous: [U2 How a chat assistant answers your message, from send to streamed reply](./02-how-a-chat-assistant-answers-your-message-from-send-to-streamed-reply.md) | Next: [U4 How prompt caching saves money on repeated context](./04-how-prompt-caching-saves-money-on-repeated-context.md)

Related: [2.6 Streaming responses](../concepts/02-llm-calls/02-06-streaming-responses.md), [9.3 Streaming in the user interface](../concepts/09-production/09-03-streaming-in-the-user-interface.md), [9.2 Latency: where the time goes](../concepts/09-production/09-02-latency-where-the-time-goes.md)

Go deeper: [Latency and streaming](https://www.masterdexter.io/learn/llmops/latency-and-streaming)
