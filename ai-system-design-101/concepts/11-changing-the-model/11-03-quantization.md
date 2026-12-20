# 11.3 Quantization

How storing model weights with fewer bits makes a model smaller and cheaper to serve, and what you can lose.

[DIAGRAM: the same model at 16-bit, 8-bit and 4-bit, with the memory for its weights shrinking at each step and an eval score next to each version.]

A model's weights are numbers, and most models are trained and released with 16 bits per weight.

Quantization stores those numbers with fewer bits, for example 8 or 4, so the model needs less GPU memory and often generates faster, because less data moves through memory for every token.

For example, a 7 billion parameter model needs about 14 GB for its weights at 16 bits and about 3.5 GB at 4 bits, before the KV cache and other overhead.

That is why quantization lets many open-weight models run on a single GPU or a laptop.

The cost is precision, since each weight is rounded to fewer possible values, and some of the model's quality can go with it.

8-bit is often close to the original, while 4-bit loses more, and how much depends on the model, the quantization method and your task.

So treat a quantized model as a different model and run your own eval set on it before you switch, instead of trusting a general claim that it is just as good.

## What breaks in production

- a 4-bit model that looks fine in chat and fails on numbers, code or long instructions in your app
- GPU memory planned for the weights only, then the KV cache runs out under real traffic
- quality compared on a different eval set than the one used for the full-precision model

## Try it

Run the same 20 questions from your eval set on a model at 16 bits and at 4 bits, and note every answer that changes.

---

Part 1: Concepts > Changing the model | Last checked: December 2026

Previous: [11.2 LoRA in one picture](./11-02-lora-in-one-picture.md) | Next: [11.4 Distillation](./11-04-distillation.md)

Related: [C22 Full precision vs quantized model](../../which-one-to-choose/22-full-precision-vs-quantized-model.md), [U5 How the KV cache speeds up generation](../../under-the-hood/05-how-the-kv-cache-speeds-up-generation.md), [C16 vLLM vs SGLang vs Ollama](../../which-one-to-choose/16-vllm-vs-sglang-vs-ollama.md)

Go deeper: [Quantization](https://www.masterdexter.io/learn/model-adaptation/quantization)
