# C22 Full precision vs quantized model

Whether to run a model at its released precision or in fewer bits to save memory and money.

[DIAGRAM: The same model shown at 16-bit, 8-bit and 4-bit, with the GPU memory each needs for its weights and its score on the same eval set.]

A full precision model stores its weights in 16-bit or 32-bit floating point, and most open-weight models are released in a 16-bit format like BF16.

A quantized model stores its weights, and sometimes activations or the KV cache, in fewer bits like 8 or 4, so it needs less memory and often runs faster, with some loss of quality that depends on the model, the method and the task.

For example, at 4 bits per weight the weights take roughly a quarter of the memory they need at 16 bits, which can move a model from 2 GPUs to 1.

## How they differ

| | Full precision | Quantized |
|---|---|---|
| Memory for weights | highest | about half at 8-bit and a quarter at 4-bit, compared to 16-bit |
| Speed | baseline | often faster, depending on hardware and kernels |
| Quality | the reference | from no visible change to a clear drop, measure it on your task |

## Pick full precision when

- you are measuring the baseline quality you will compare everything else against
- a quantized version drops on your eval set and you have the memory to avoid it

## Pick a quantized model when

- the model has to fit on a smaller GPU or a laptop
- you want to serve more concurrent users on the same GPUs
- an 8-bit or 4-bit version passes your eval set

---

Part 3: Which one to choose | Last checked: December 2026

Previous: [C21 Full fine-tuning vs LoRA](./21-full-fine-tuning-vs-lora.md) | Next: [C23 Guardrails vs evals](./23-guardrails-vs-evals.md)

Related: [11.3 Quantization](../concepts/11-changing-the-model/11-03-quantization.md), [C16 vLLM vs SGLang vs Ollama](./16-vllm-vs-sglang-vs-ollama.md), [C20 Small model vs large model](./20-small-model-vs-large-model.md)

Go deeper: [Quantization](https://www.masterdexter.io/learn/model-adaptation/quantization)
