# U25 How speculative decoding makes generation faster

How a small draft model guesses ahead so the large model can confirm several tokens at once.

[DIAGRAM: a small draft model proposing 4 tokens, the large target model checking all 4 in one forward pass, accepting the first 3 and replacing the 4th, and the output moving forward 4 tokens in one step.]

You are following one decoding step with speculative decoding, where a cheap draft proposes tokens and the large target model verifies them.

## Step by step

1. a draft, either a smaller model or extra prediction heads on the target model, quickly generates a few tokens ahead, for example 4
2. the target model runs one forward pass over the context plus all 4 draft tokens
3. that pass gives the target model's own prediction at each of those positions
4. draft tokens are accepted from left to right while they agree with the target model, using an acceptance rule that keeps the output distribution the same as the target model alone
5. at the first rejected token, the target model's own token is used instead
6. the output moves forward by the accepted tokens plus one, and the next step starts

## Why it matters

Generating one token is usually limited by reading the model weights from memory, not by computation, so checking 4 tokens in one pass takes about as long as generating 1, and every accepted draft token saves time.

Quality doesn't change, because the target model approves every token, so the speedup depends on how often the draft guesses right on your traffic.

## What breaks in production

- a draft that guesses poorly on your domain, so most tokens are rejected and you pay for both models
- large batches on a busy server, where the GPU is already doing full work and the gain shrinks
- a draft model with a different tokenizer from the target, which many implementations don't support

---

Part 2: Under the hood | Last checked: December 2026

Previous: [U24 How LoRA adapters are served on one base model](./24-how-lora-adapters-are-served-on-one-base-model.md) | Next: [U26 How a multimodal model reads an image or PDF](./26-how-a-multimodal-model-reads-an-image-or-pdf.md)

Related: [U5 How the KV cache speeds up generation](./05-how-the-kv-cache-speeds-up-generation.md), [9.2 Latency: where the time goes](../concepts/09-production/09-02-latency-where-the-time-goes.md), [C16 vLLM vs SGLang vs Ollama](../which-one-to-choose/16-vllm-vs-sglang-vs-ollama.md)

Go deeper: [Inference optimization](https://www.masterdexter.io/learn/llmops/inference-optimization)
