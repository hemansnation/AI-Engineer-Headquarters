# 2.10 Multimodal input: images, audio and PDFs

What changes when you send images, audio and documents to a model, and what to watch for.

[DIAGRAM: an image, an audio clip and a PDF going into a multimodal model, each turned into tokens, with a text answer coming out and a validation step after it.]

Multimodal models accept more than text, so you can send an image, a scanned page, a PDF or audio in the same request as your question.

The model turns each input into tokens, so an image or a PDF page uses part of your context window and adds to your cost like text does, and a high-resolution image can use many tokens.

PDF support differs by provider, and some send both the extracted text and an image of each page to the model, which helps with charts and layouts but costs more than text alone.

Audio can go to a model that accepts audio directly, or through a speech-to-text step first, which gives you a transcript you can log and check.

Multimodal input is useful for screenshots, forms, receipts and diagrams, but models can still misread small text, handwriting and numbers in tables.

So when you extract values like amounts or dates from an image, validate them against rules or another source before you use them.

Check your provider's docs for supported file types, size limits and how many images or pages one request can take.

## What breaks in production

- a long PDF sent with every question, using most of the context and the budget for a short answer
- an amount misread from a blurry receipt and saved without validation
- an image downscaled before the model sees it, so the small text the user cares about is no longer readable

## Try it

Send 10 of your real documents or images to a model, extract the same fields from each, and check every value by hand.

---

Part 1: Concepts > LLM calls | Last checked: December 2026

Previous: [2.9 Choosing a model: large, small, reasoning, open-weight](./02-09-choosing-a-model-large-small-reasoning-open-weight.md) | Next: [3.1 System prompt and user prompt](../03-prompts-and-structured-output/03-01-system-prompt-and-user-prompt.md)

Related: [U26 How a multimodal model reads an image or PDF](../../under-the-hood/26-how-a-multimodal-model-reads-an-image-or-pdf.md), [5.3 Parsing documents: PDFs, tables and scans](../05-retrieval-and-rag/05-03-parsing-documents-pdfs-tables-and-scans.md), [6.14 Voice agents](../06-agents-and-tools/06-14-voice-agents.md)

Go deeper: [Multimodal models](https://www.masterdexter.io/learn/llm-fundamentals/multimodal-models)
