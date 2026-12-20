# U1 How an LLM picks the next token

What happens inside one generation step, from your prompt to the next piece of text.

[DIAGRAM: your prompt split into tokens, passing through the model, coming out as a probability list over the whole vocabulary, temperature and top-p trimming that list, and one token being picked and added to the input for the next step.]

You are following one step of generation, which the model repeats once for every token in the answer.

## Step by step

1. the tokenizer turns your prompt into token IDs, pieces of words from a fixed vocabulary
2. each token ID becomes a vector, and the model adds information about its position
3. the transformer layers run attention, so each position can use every token before it
4. at the last position, the model outputs a score, called a logit, for every token in the vocabulary
5. softmax turns those scores into probabilities that add up to 1
6. temperature and top-p reshape or trim that list, and one token is sampled from it
7. the picked token is added to the input, and the loop runs again until a stop token or the max token limit

## Why it matters

The model doesn't write an answer in one go, it runs one pass per output token, which is why long answers take longer and why most providers charge more for output tokens than for input tokens.

Because each token is sampled from probabilities, a higher temperature gives more varied text, and even temperature 0 is not a promise of identical output on every call with most providers.

## What breaks in production

- a max token limit set too low, so a JSON answer is cut off in the middle and fails to parse
- a high temperature on a task that needs exact values like IDs or amounts
- tests that compare exact strings because someone assumed temperature 0 always gives the same answer

---

Part 2: Under the hood | Last checked: December 2026

Previous: [13.8 Design long-term memory for an assistant](../concepts/13-interview-corner/13-08-design-long-term-memory-for-an-assistant.md) | Next: [U2 How a chat assistant answers your message, from send to streamed reply](./02-how-a-chat-assistant-answers-your-message-from-send-to-streamed-reply.md)

Related: [2.4 Temperature and sampling](../concepts/02-llm-calls/02-04-temperature-and-sampling.md), [2.2 Tokens: what you pay for](../concepts/02-llm-calls/02-02-tokens-what-you-pay-for.md), [U5 How the KV cache speeds up generation](./05-how-the-kv-cache-speeds-up-generation.md)

Go deeper: [How an LLM works](https://www.masterdexter.io/learn/llm-fundamentals/how-an-llm-works)
