# P25 How Netflix uses one foundation model for recommendations

Source: [InfoQ, Foundation models for ranking, a QCon London 2025 talk by Moumita Bhattacharya of Netflix](https://www.infoq.com/presentations/foundation-models-ranking)

How Netflix replaced separate ranking models with one contextual model and added a foundation model trained on viewing history.

[DIAGRAM: one user's viewing history turned into a sequence of title tokens, fed to a foundation model, whose user representation flows into a single ranking model that serves search, title-to-title recommendations and other rows based on the context it receives.]

## Problem

The talk says each Netflix use case, like search, title-to-title recommendations and notifications, had its own pipeline for labels, features, training and serving, and each one needed its own maintenance.

## What they built

1. UniCoRn, one ranking model for search and recommendation, which takes the task type, the query or source title, country and language as context
2. a user foundation model, a decoder-only transformer trained from scratch on engagement history, where each title is a token and repeated watches are rolled into one token
3. training to predict the next title from a user's history, plus an objective that predicts user intent
4. downstream models that use it by fine-tuning it together with the application model, or by fine-tuning it and taking its embeddings
5. saved checkpoints updated for new titles instead of retraining every day

The speaker reports that UniCoRn replaced 4 production models, and that adding the foundation model gave a 7% and 10% offline increase for search and recommendation tasks.

## What you can take from it

- when several models learn from the same data and differ only in context, check whether one model with that context as input can replace them
- put the shared learning in one place and let each product use it as embeddings or a fine-tuned copy
- decide how new items enter the model before launch, because a catalog changes faster than you retrain

---

Part 4: Inside real AI products | Last checked: December 2026

Previous: [P24 How Perplexity's answer engine searches the web](./24-how-perplexity-s-answer-engine-searches-the-web.md) | Next: [P26 How Instacart's Maple runs millions of LLM prompts in batch](./26-how-instacart-s-maple-runs-millions-of-llm-prompts-in-batch.md)

Related: [5.5 Embeddings](../concepts/05-retrieval-and-rag/05-05-embeddings.md), [11.1 When to fine-tune](../concepts/11-changing-the-model/11-01-when-to-fine-tune.md), [12.6 Router plus specialists](../concepts/12-design-patterns/12-06-router-plus-specialists.md)

Go deeper: [When to fine-tune](https://www.masterdexter.io/learn/model-adaptation/when-to-fine-tune)
