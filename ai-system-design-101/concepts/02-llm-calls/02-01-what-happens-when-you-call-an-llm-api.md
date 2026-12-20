# 2.1 What happens when you call an LLM API

What your request contains, what the provider does with it, and what comes back.

[DIAGRAM: your app sending a request (model name, messages, settings) over HTTPS to the provider, the text turned into tokens, the model generating output tokens one at a time, and a response coming back with the text, a stop reason and token counts.]

When you call an LLM API, you send an HTTPS request with the model name, a list of messages and settings like the maximum output length and the temperature.

The provider turns your text into tokens, processes all the input tokens together, and then generates the answer one token at a time, where each new token depends on everything before it.

That is why the length of the output usually affects response time more than the length of the input.

The response comes back with the generated text, a stop reason that tells you why generation ended, and the number of input and output tokens, which is what you are billed for.

The model keeps no memory between calls, so if you want it to know the earlier conversation, you send that history again in every request.

Check the stop reason in your code, because a response cut off at the maximum length can look like a complete answer.

## What breaks in production

- a response cut off at the token limit and shown to the user as if it were complete
- chat history growing with every turn until requests become slow and expensive
- an API key in frontend code, so anyone can call the API on your account

## Try it

Log the stop reason and token counts for 20 requests in your app and check how many of them hit the length limit.

---

Part 1: Concepts > LLM calls | Last checked: December 2026

Previous: [1.5 How to read the diagrams in this guide](../01-start-here/01-05-how-to-read-the-diagrams-in-this-guide.md) | Next: [2.2 Tokens: what you pay for](./02-02-tokens-what-you-pay-for.md)

Related: [2.2 Tokens: what you pay for](./02-02-tokens-what-you-pay-for.md), [2.3 Context window: what the model can see](./02-03-context-window-what-the-model-can-see.md), [U1 How an LLM picks the next token](../../under-the-hood/01-how-an-llm-picks-the-next-token.md)

Go deeper: [How an LLM works](https://www.masterdexter.io/learn/llm-fundamentals/how-an-llm-works)
