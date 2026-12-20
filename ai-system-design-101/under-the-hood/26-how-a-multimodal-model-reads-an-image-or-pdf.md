# U26 How a multimodal model reads an image or PDF

How an image or a PDF page becomes tokens the model can read next to your text.

[DIAGRAM: an image cut into a grid of patches, a vision encoder turning the patches into vectors, a projection layer mapping them into the LLM's token space, and those image tokens placed in the sequence next to the text tokens.]

You are following one image, and then one PDF, through a vision-language model.

## Step by step

1. the image is resized or tiled to sizes the model supports
2. it is cut into small square patches
3. a vision encoder turns the patches into vectors
4. in many models, a projection layer maps those vectors into the same space as the LLM's text token embeddings
5. the image tokens are placed in the sequence next to your text, and the model attends over both
6. for a PDF, many APIs extract the text of each page and also send each page as an image, depending on the provider
7. the model answers from both, and the image tokens count toward your input tokens and context window

## Why it matters

An image costs input tokens like text does, so a large image or a long PDF can cost more than you expect, and resizing changes both the cost and what the model can read.

Small text, dense tables and handwriting can get lost when an image is downscaled, so for documents where exact values matter, a parsing step with OCR or layout extraction often works better than sending raw pages.

## What breaks in production

- a scanned invoice downscaled so far that the model guesses the digits
- a 200-page PDF sent with every question, using most of the context and the budget
- a chart read with confident but wrong numbers, with nothing in the output to warn you

---

Part 2: Under the hood | Last checked: December 2026

Previous: [U25 How speculative decoding makes generation faster](./25-how-speculative-decoding-makes-generation-faster.md) | Next: [C1 RAG vs fine-tuning](../which-one-to-choose/01-rag-vs-fine-tuning.md)

Related: [2.10 Multimodal input: images, audio and PDFs](../concepts/02-llm-calls/02-10-multimodal-input-images-audio-and-pdfs.md), [5.3 Parsing documents: PDFs, tables and scans](../concepts/05-retrieval-and-rag/05-03-parsing-documents-pdfs-tables-and-scans.md), [U1 How an LLM picks the next token](./01-how-an-llm-picks-the-next-token.md)

Go deeper: [Multimodal models](https://www.masterdexter.io/learn/llm-fundamentals/multimodal-models)
