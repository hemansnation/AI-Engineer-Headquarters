# C16 vLLM vs SGLang vs Ollama

Which engine to run open-weight models with, depending on whether you serve many users or one machine.

[DIAGRAM: VLLM and SGLang each on a GPU server taking many concurrent requests through an OpenAI-compatible endpoint, and Ollama on a laptop serving one developer through a local API.]

vLLM is an inference and serving engine with PagedAttention for KV cache memory, continuous batching, prefix caching, multi-LoRA support and an OpenAI-compatible API server.

SGLang is a serving framework built for low latency and high throughput, with RadixAttention, prefix caching, multi-GPU parallelism and OpenAI-compatible APIs.

Ollama runs open models on your own computer, with a local API that includes OpenAI-compatible endpoints, and it can import GGUF model files.

Whichever you test, measure throughput and time to first token at p50 and p95 on your own prompts, because published numbers come from someone else's workload.

## How they differ

| | vLLM | SGLang | Ollama |
|---|---|---|---|
| Built for | serving many users | serving many users, strong prefix reuse | running models on one machine |
| Key mechanism | PagedAttention and continuous batching | RadixAttention and prefix caching | a simple local runtime |
| API | OpenAI-compatible server | OpenAI-compatible APIs | local API with OpenAI-compatible endpoints |

## Pick vLLM when

- you serve open-weight models in production to many concurrent users
- you need to serve several LoRA adapters or use a wide range of quantization formats

## Pick SGLang when

- many requests share long prefixes, like agents that send the same system prompt and tool list every time
- you benchmarked it against vLLM on your workload and it did better

## Pick Ollama when

- you run models on a laptop, for a prototype or an offline demo
- traffic is low and easy setup matters more than throughput

Sources: [vLLM docs](https://docs.vllm.ai/en/latest/), [SGLang docs](https://docs.sglang.io/), [Ollama docs](https://docs.ollama.com/index), [Ollama OpenAI compatibility](https://docs.ollama.com/api/openai-compatibility), [Ollama import](https://docs.ollama.com/import)

---

Part 3: Which one to choose | Last checked: December 2026

Previous: [C15 LlamaIndex vs LangChain](./15-llamaindex-vs-langchain.md) | Next: [C17 Hosted API vs self-hosted model](./17-hosted-api-vs-self-hosted-model.md)

Related: [C17 Hosted API vs self-hosted model](./17-hosted-api-vs-self-hosted-model.md), [U5 How the KV cache speeds up generation](../under-the-hood/05-how-the-kv-cache-speeds-up-generation.md), [U24 How LoRA adapters are served on one base model](../under-the-hood/24-how-lora-adapters-are-served-on-one-base-model.md)

Go deeper: [vLLM vs SGLang vs Ollama](https://www.masterdexter.io/learn/compare/vllm-vs-sglang-vs-ollama)
