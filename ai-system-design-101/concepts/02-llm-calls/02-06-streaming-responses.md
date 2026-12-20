# 2.6 Streaming responses

Sending the answer to the user while it is generated, so they see text quickly instead of waiting for the full response.

[DIAGRAM: a timeline comparing a normal response, blank until the full answer arrives, with a streamed response, where the first words appear after a short wait and the rest arrives in chunks.]

Without streaming, your app waits until the model has generated the whole answer, so the user looks at a spinner for the full generation time.

With streaming, the provider sends tokens as they are generated, usually over server-sent events, and your app forwards them to the user as they arrive.

The total time stays about the same, but the time to the first token is much shorter, and in a chat interface that is the wait users notice.

Streaming makes your code harder in a few places.

You only have the full output at the end, so validation, moderation and saving the message either wait for the stream to finish or work on partial text.

Token counts and the stop reason usually arrive in the final event, so your logging has to wait for it.

Tool calls also arrive in pieces, so you collect the full arguments before you run the tool.

Streaming helps when a person reads the answer, but for a background job or a JSON result your code parses, a normal request is usually simpler.

## What breaks in production

- an answer streamed before the output check runs, so text that should have been blocked is already on screen
- a proxy or load balancer that buffers the stream, so the user gets everything at once anyway
- a connection dropped mid-stream, with half an answer saved as if it were complete

## Try it

Measure the time to first token and the total time for your chat endpoint with and without streaming.

---

Part 1: Concepts > LLM calls | Last checked: December 2026

Previous: [2.5 Why the same prompt gives different answers](./02-05-why-the-same-prompt-gives-different-answers.md) | Next: [2.7 Rate limits, retries and timeouts](./02-07-rate-limits-retries-and-timeouts.md)

Related: [U3 How streaming sends an answer word by word](../../under-the-hood/03-how-streaming-sends-an-answer-word-by-word.md), [9.3 Streaming in the user interface](../09-production/09-03-streaming-in-the-user-interface.md), [9.2 Latency: where the time goes](../09-production/09-02-latency-where-the-time-goes.md)

Go deeper: [Latency and streaming](https://www.masterdexter.io/learn/llmops/latency-and-streaming)
