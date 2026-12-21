# AI System Design 101

[BANNER: AI System Design 101 banner image that links to the newsletter]

Short pages that explain how AI systems are designed, from your first LLM call to an agent running in production, with one diagram per topic.

This guide is for you if you are a software developer who has called an LLM API, maybe built a chatbot or a RAG demo on your laptop, and now wants to build AI systems that hold up with real data, real users and real errors.

Read it in order, or jump to the topic you are stuck on.

[ADD: 2 or 3 lines from Himanshu on why he made this guide, in his own words]

Newsletter: [masterdexter.io/newsletter](https://www.masterdexter.io/newsletter) | Free handbook: [masterdexter.io/learn](https://www.masterdexter.io/learn) | Build it with others: [AI Engineer HQ](https://www.masterdexter.io/ai-engineer-hq)

## Contents

- [Start with one weekend](#start-with-one-weekend)
- [Part 1: Concepts](#part-1-concepts)
- [Part 2: Under the hood](#part-2-under-the-hood)
- [Part 3: Which one to choose](#part-3-which-one-to-choose)
- [Part 4: Inside real AI products](#part-4-inside-real-ai-products)
- [Go deeper](#go-deeper)
- [License](#license)

## Start with one weekend

If you have one weekend, read these 20 pages in this order.

1. [1.3 Anatomy of an AI app: from user request to answer](concepts/01-start-here/01-03-anatomy-of-an-ai-app-from-user-request-to-answer.md) | [Handbook](https://www.masterdexter.io/learn/ai-system-design/llm-inference-pipeline?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
2. [2.1 What happens when you call an LLM API](concepts/02-llm-calls/02-01-what-happens-when-you-call-an-llm-api.md) | [Handbook](https://www.masterdexter.io/learn/llm-fundamentals/how-an-llm-works?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
3. [2.2 Tokens: what you pay for](concepts/02-llm-calls/02-02-tokens-what-you-pay-for.md) | [Handbook](https://www.masterdexter.io/learn/llm-fundamentals/tokens-and-tokenization?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
4. [2.3 Context window: what the model can see](concepts/02-llm-calls/02-03-context-window-what-the-model-can-see.md) | [Handbook](https://www.masterdexter.io/learn/llm-fundamentals/context-windows?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
5. [2.8 Cost of one request, one user and one month](concepts/02-llm-calls/02-08-cost-of-one-request-one-user-and-one-month.md) | [Handbook](https://www.masterdexter.io/learn/llm-fundamentals/llm-pricing-math?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
6. [3.1 System prompt and user prompt](concepts/03-prompts-and-structured-output/03-01-system-prompt-and-user-prompt.md) | [Handbook](https://www.masterdexter.io/learn/prompt-and-context-engineering/system-prompts?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
7. [3.4 Structured output: getting JSON back](concepts/03-prompts-and-structured-output/03-04-structured-output-getting-json-back.md) | [Handbook](https://www.masterdexter.io/learn/llm-fundamentals/structured-outputs-and-function-calling?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
8. [3.5 Function calling](concepts/03-prompts-and-structured-output/03-05-function-calling.md) | [Handbook](https://www.masterdexter.io/learn/llm-fundamentals/structured-outputs-and-function-calling?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
9. [5.1 What is RAG?](concepts/05-retrieval-and-rag/05-01-what-is-rag.md) | [Handbook](https://www.masterdexter.io/learn/retrieval-and-rag?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
10. [5.2 RAG pipeline end to end: ingest and query](concepts/05-retrieval-and-rag/05-02-rag-pipeline-end-to-end-ingest-and-query.md) | [Handbook](https://www.masterdexter.io/learn/retrieval-and-rag?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
11. [5.4 Chunking](concepts/05-retrieval-and-rag/05-04-chunking.md) | [Handbook](https://www.masterdexter.io/learn/retrieval-and-rag/chunking-strategies?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
12. [5.5 Embeddings](concepts/05-retrieval-and-rag/05-05-embeddings.md) | [Handbook](https://www.masterdexter.io/learn/retrieval-and-rag/embedding-model-selection?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
13. [6.1 Agent: an LLM that decides its own next step](concepts/06-agents-and-tools/06-01-agent-an-llm-that-decides-its-own-next-step.md) | [Handbook](https://www.masterdexter.io/learn/agents-and-tool-use/workflows-vs-agents?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
14. [6.2 Agent loop: think, act, observe](concepts/06-agents-and-tools/06-02-agent-loop-think-act-observe.md) | [Handbook](https://www.masterdexter.io/learn/agents-and-tool-use?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
15. [7.2 Traces: recording what happened on each request](concepts/07-evals/07-02-traces-recording-what-happened-on-each-request.md) | [Handbook](https://www.masterdexter.io/learn/evals-and-reliability/what-a-trace-records?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
16. [7.4 Pass or fail checks](concepts/07-evals/07-04-pass-or-fail-checks.md) | [Handbook](https://www.masterdexter.io/learn/evals-and-reliability/pass-fail-vs-likert?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
17. [8.5 Prompt injection: direct and indirect](concepts/08-guardrails-and-security/08-05-prompt-injection-direct-and-indirect.md) | [Handbook](https://www.masterdexter.io/learn/security-and-governance/prompt-injection?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
18. [9.2 Latency: where the time goes](concepts/09-production/09-02-latency-where-the-time-goes.md) | [Handbook](https://www.masterdexter.io/learn/llmops/latency-and-streaming?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
19. [U2 How a chat assistant answers your message, from send to streamed reply](under-the-hood/02-how-a-chat-assistant-answers-your-message-from-send-to-streamed-reply.md) | [Handbook](https://www.masterdexter.io/learn/teardowns/chat-assistant-query-path?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
20. [P12 How DoorDash answers delivery-driver support with RAG and guardrails](inside-real-ai-products/12-how-doordash-answers-delivery-driver-support-with-rag-and-guardrails.md) | [Handbook](https://www.masterdexter.io/learn/ai-system-design/reference/customer-support-assistant?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)

## Part 1: Concepts

117 topics in 13 sections, in reading order.

### 1. Start here

- [1.1 What is AI system design?](concepts/01-start-here/01-01-what-is-ai-system-design.md) | [Handbook](https://www.masterdexter.io/learn/ai-system-design?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [1.2 AI system design vs classic system design](concepts/01-start-here/01-02-ai-system-design-vs-classic-system-design.md) | [Handbook](https://www.masterdexter.io/learn/ai-system-design/non-functional-requirements?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [1.3 Anatomy of an AI app: from user request to answer](concepts/01-start-here/01-03-anatomy-of-an-ai-app-from-user-request-to-answer.md) | [Handbook](https://www.masterdexter.io/learn/ai-system-design/llm-inference-pipeline?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [1.4 What changed in AI systems in 2026](concepts/01-start-here/01-04-what-changed-in-ai-systems-in-2026.md)
- [1.5 How to read the diagrams in this guide](concepts/01-start-here/01-05-how-to-read-the-diagrams-in-this-guide.md)

### 2. LLM calls

- [2.1 What happens when you call an LLM API](concepts/02-llm-calls/02-01-what-happens-when-you-call-an-llm-api.md) | [Handbook](https://www.masterdexter.io/learn/llm-fundamentals/how-an-llm-works?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [2.2 Tokens: what you pay for](concepts/02-llm-calls/02-02-tokens-what-you-pay-for.md) | [Handbook](https://www.masterdexter.io/learn/llm-fundamentals/tokens-and-tokenization?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [2.3 Context window: what the model can see](concepts/02-llm-calls/02-03-context-window-what-the-model-can-see.md) | [Handbook](https://www.masterdexter.io/learn/llm-fundamentals/context-windows?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [2.4 Temperature and sampling](concepts/02-llm-calls/02-04-temperature-and-sampling.md) | [Handbook](https://www.masterdexter.io/learn/llm-fundamentals/sampling-temperature-top-p?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [2.5 Why the same prompt gives different answers](concepts/02-llm-calls/02-05-why-the-same-prompt-gives-different-answers.md) | [Handbook](https://www.masterdexter.io/learn/llm-fundamentals/nondeterminism?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [2.6 Streaming responses](concepts/02-llm-calls/02-06-streaming-responses.md) | [Handbook](https://www.masterdexter.io/learn/llmops/latency-and-streaming?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [2.7 Rate limits, retries and timeouts](concepts/02-llm-calls/02-07-rate-limits-retries-and-timeouts.md) | [Handbook](https://www.masterdexter.io/learn/evals-and-reliability/reliability-patterns?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [2.8 Cost of one request, one user and one month](concepts/02-llm-calls/02-08-cost-of-one-request-one-user-and-one-month.md) | [Handbook](https://www.masterdexter.io/learn/llm-fundamentals/llm-pricing-math?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [2.9 Choosing a model: large, small, reasoning, open-weight](concepts/02-llm-calls/02-09-choosing-a-model-large-small-reasoning-open-weight.md) | [Handbook](https://www.masterdexter.io/learn/llm-fundamentals/choosing-a-model?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [2.10 Multimodal input: images, audio and PDFs](concepts/02-llm-calls/02-10-multimodal-input-images-audio-and-pdfs.md) | [Handbook](https://www.masterdexter.io/learn/llm-fundamentals/multimodal-models?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)

### 3. Prompts and structured output

- [3.1 System prompt and user prompt](concepts/03-prompts-and-structured-output/03-01-system-prompt-and-user-prompt.md) | [Handbook](https://www.masterdexter.io/learn/prompt-and-context-engineering/system-prompts?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [3.2 Prompt templates and variables](concepts/03-prompts-and-structured-output/03-02-prompt-templates-and-variables.md) | [Handbook](https://www.masterdexter.io/learn/prompt-and-context-engineering/production-prompting?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [3.3 Few-shot examples](concepts/03-prompts-and-structured-output/03-03-few-shot-examples.md) | [Handbook](https://www.masterdexter.io/learn/prompt-and-context-engineering/few-shot-examples?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [3.4 Structured output: getting JSON back](concepts/03-prompts-and-structured-output/03-04-structured-output-getting-json-back.md) | [Handbook](https://www.masterdexter.io/learn/llm-fundamentals/structured-outputs-and-function-calling?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [3.5 Function calling](concepts/03-prompts-and-structured-output/03-05-function-calling.md) | [Handbook](https://www.masterdexter.io/learn/llm-fundamentals/structured-outputs-and-function-calling?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [3.6 Validating model output](concepts/03-prompts-and-structured-output/03-06-validating-model-output.md) | [Handbook](https://www.masterdexter.io/learn/evals-and-reliability/reliability-patterns?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [3.7 Prompt versioning](concepts/03-prompts-and-structured-output/03-07-prompt-versioning.md) | [Handbook](https://www.masterdexter.io/learn/prompt-and-context-engineering/prompt-versioning?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [3.8 Prompt caching](concepts/03-prompts-and-structured-output/03-08-prompt-caching.md) | [Handbook](https://www.masterdexter.io/learn/prompt-and-context-engineering/prompt-caching?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)

### 4. Context and memory

- [4.1 Context engineering: what goes into each call](concepts/04-context-and-memory/04-01-context-engineering-what-goes-into-each-call.md) | [Handbook](https://www.masterdexter.io/learn/prompt-and-context-engineering/context-engineering?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [4.2 Chat history and conversation memory](concepts/04-context-and-memory/04-02-chat-history-and-conversation-memory.md) | [Handbook](https://www.masterdexter.io/learn/llm-fundamentals/context-windows?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [4.3 Summarizing long conversations](concepts/04-context-and-memory/04-03-summarizing-long-conversations.md) | [Handbook](https://www.masterdexter.io/learn/prompt-and-context-engineering/context-compression?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [4.4 Short-term and long-term memory](concepts/04-context-and-memory/04-04-short-term-and-long-term-memory.md) | [Handbook](https://www.masterdexter.io/learn/agents-and-tool-use/agent-memory?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [4.5 Per-user memory and privacy](concepts/04-context-and-memory/04-05-per-user-memory-and-privacy.md) | [Handbook](https://www.masterdexter.io/learn/security-and-governance/data-leakage-and-pii?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [4.6 Context budget: what to cut first](concepts/04-context-and-memory/04-06-context-budget-what-to-cut-first.md) | [Handbook](https://www.masterdexter.io/learn/llm-fundamentals/context-windows?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)

### 5. Retrieval and RAG

- [5.1 What is RAG?](concepts/05-retrieval-and-rag/05-01-what-is-rag.md) | [Handbook](https://www.masterdexter.io/learn/retrieval-and-rag?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [5.2 RAG pipeline end to end: ingest and query](concepts/05-retrieval-and-rag/05-02-rag-pipeline-end-to-end-ingest-and-query.md) | [Handbook](https://www.masterdexter.io/learn/retrieval-and-rag?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [5.3 Parsing documents: PDFs, tables and scans](concepts/05-retrieval-and-rag/05-03-parsing-documents-pdfs-tables-and-scans.md) | [Handbook](https://www.masterdexter.io/learn/retrieval-and-rag/document-parsing?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [5.4 Chunking](concepts/05-retrieval-and-rag/05-04-chunking.md) | [Handbook](https://www.masterdexter.io/learn/retrieval-and-rag/chunking-strategies?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [5.5 Embeddings](concepts/05-retrieval-and-rag/05-05-embeddings.md) | [Handbook](https://www.masterdexter.io/learn/retrieval-and-rag/embedding-model-selection?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [5.6 Vector databases](concepts/05-retrieval-and-rag/05-06-vector-databases.md) | [Handbook](https://www.masterdexter.io/learn/retrieval-and-rag/vector-databases?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [5.7 Similarity search](concepts/05-retrieval-and-rag/05-07-similarity-search.md) | [Handbook](https://www.masterdexter.io/learn/ai-data-structures-and-algorithms/nearest-neighbour-search?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [5.8 Hybrid search](concepts/05-retrieval-and-rag/05-08-hybrid-search.md) | [Handbook](https://www.masterdexter.io/learn/retrieval-and-rag/hybrid-search?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [5.9 Reranking](concepts/05-retrieval-and-rag/05-09-reranking.md) | [Handbook](https://www.masterdexter.io/learn/retrieval-and-rag/reranking?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [5.10 Query rewriting](concepts/05-retrieval-and-rag/05-10-query-rewriting.md) | [Handbook](https://www.masterdexter.io/learn/retrieval-and-rag/query-rewriting?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [5.11 Metadata filters and access control](concepts/05-retrieval-and-rag/05-11-metadata-filters-and-access-control.md) | [Handbook](https://www.masterdexter.io/learn/retrieval-and-rag/metadata-filtering-and-access-control?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [5.12 Citations: showing where an answer came from](concepts/05-retrieval-and-rag/05-12-citations-showing-where-an-answer-came-from.md)
- [5.13 Keeping the index fresh](concepts/05-retrieval-and-rag/05-13-keeping-the-index-fresh.md) | [Handbook](https://www.masterdexter.io/learn/data-for-ai/data-pipelines?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [5.14 Agentic RAG: when retrieval needs a plan](concepts/05-retrieval-and-rag/05-14-agentic-rag-when-retrieval-needs-a-plan.md) | [Handbook](https://www.masterdexter.io/learn/retrieval-and-rag/agentic-rag?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [5.15 Why RAG answers go wrong](concepts/05-retrieval-and-rag/05-15-why-rag-answers-go-wrong.md) | [Handbook](https://www.masterdexter.io/learn/retrieval-and-rag/rag-failure-modes?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)

### 6. Agents and tools

- [6.1 Agent: an LLM that decides its own next step](concepts/06-agents-and-tools/06-01-agent-an-llm-that-decides-its-own-next-step.md) | [Handbook](https://www.masterdexter.io/learn/agents-and-tool-use/workflows-vs-agents?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [6.2 Agent loop: think, act, observe](concepts/06-agents-and-tools/06-02-agent-loop-think-act-observe.md) | [Handbook](https://www.masterdexter.io/learn/agents-and-tool-use?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [6.3 Designing a tool](concepts/06-agents-and-tools/06-03-designing-a-tool.md) | [Handbook](https://www.masterdexter.io/learn/agents-and-tool-use/tool-design?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [6.4 MCP: connecting tools to any model](concepts/06-agents-and-tools/06-04-mcp-connecting-tools-to-any-model.md) | [Handbook](https://www.masterdexter.io/learn/agents-and-tool-use/model-context-protocol?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [6.5 Planning patterns: ReAct and plan-and-execute](concepts/06-agents-and-tools/06-05-planning-patterns-react-and-plan-and-execute.md) | [Handbook](https://www.masterdexter.io/learn/agents-and-tool-use/planning-patterns?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [6.6 Agent memory and state](concepts/06-agents-and-tools/06-06-agent-memory-and-state.md) | [Handbook](https://www.masterdexter.io/learn/agents-and-tool-use/agent-memory?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [6.7 Multi-agent systems: planner, workers and reviewer](concepts/06-agents-and-tools/06-07-multi-agent-systems-planner-workers-and-reviewer.md) | [Handbook](https://www.masterdexter.io/learn/agents-and-tool-use/multi-agent-systems?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [6.8 Agent skills: packaged instructions an agent loads when needed](concepts/06-agents-and-tools/06-08-agent-skills-packaged-instructions-an-agent-loads-when-needed.md)
- [6.9 Human approval steps](concepts/06-agents-and-tools/06-09-human-approval-steps.md) | [Handbook](https://www.masterdexter.io/learn/agents-and-tool-use/human-in-the-loop?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [6.10 Loop limits and agent cost](concepts/06-agents-and-tools/06-10-loop-limits-and-agent-cost.md) | [Handbook](https://www.masterdexter.io/learn/agents-and-tool-use/agent-cost-control?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [6.11 When a tool fails: retries and recovery](concepts/06-agents-and-tools/06-11-when-a-tool-fails-retries-and-recovery.md) | [Handbook](https://www.masterdexter.io/learn/agents-and-tool-use/agent-state-and-recovery?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [6.12 Background agents that run without you watching](concepts/06-agents-and-tools/06-12-background-agents-that-run-without-you-watching.md) | [Handbook](https://www.masterdexter.io/learn/ai-system-design/patterns/async-job-queue?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [6.13 Browser and computer-use agents](concepts/06-agents-and-tools/06-13-browser-and-computer-use-agents.md) | [Handbook](https://www.masterdexter.io/learn/agents-and-tool-use/computer-use-agents?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [6.14 Voice agents](concepts/06-agents-and-tools/06-14-voice-agents.md) | [Handbook](https://www.masterdexter.io/learn/agents-and-tool-use/voice-agents?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)

### 7. Evals

- [7.1 Why benchmark scores don't tell you if your app works](concepts/07-evals/07-01-why-benchmark-scores-don-t-tell-you-if-your-app-works.md) | [Handbook](https://www.masterdexter.io/learn/evals-and-reliability/benchmarks-vs-product-evals?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [7.2 Traces: recording what happened on each request](concepts/07-evals/07-02-traces-recording-what-happened-on-each-request.md) | [Handbook](https://www.masterdexter.io/learn/evals-and-reliability/what-a-trace-records?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [7.3 Reading traces to find failures](concepts/07-evals/07-03-reading-traces-to-find-failures.md) | [Handbook](https://www.masterdexter.io/learn/evals-and-reliability/find-failure-modes-in-traces?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [7.4 Pass or fail checks](concepts/07-evals/07-04-pass-or-fail-checks.md) | [Handbook](https://www.masterdexter.io/learn/evals-and-reliability/pass-fail-vs-likert?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [7.5 Code checks and LLM judges](concepts/07-evals/07-05-code-checks-and-llm-judges.md) | [Handbook](https://www.masterdexter.io/learn/evals-and-reliability/check-your-llm-judge?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [7.6 Checking your LLM judge](concepts/07-evals/07-06-checking-your-llm-judge.md) | [Handbook](https://www.masterdexter.io/learn/evals-and-reliability/check-your-llm-judge?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [7.7 Building an eval set](concepts/07-evals/07-07-building-an-eval-set.md) | [Handbook](https://www.masterdexter.io/learn/evals-and-reliability/eval-set-from-production?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [7.8 Evaluating RAG: retrieval and answer separately](concepts/07-evals/07-08-evaluating-rag-retrieval-and-answer-separately.md) | [Handbook](https://www.masterdexter.io/learn/evals-and-reliability/evaluate-rag-in-two-halves?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [7.9 Evaluating agents step by step](concepts/07-evals/07-09-evaluating-agents-step-by-step.md) | [Handbook](https://www.masterdexter.io/learn/evals-and-reliability/evaluate-agents-end-to-end?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [7.10 Evals in CI: blocking a bad release](concepts/07-evals/07-10-evals-in-ci-blocking-a-bad-release.md) | [Handbook](https://www.masterdexter.io/learn/evals-and-reliability/ci-gates-and-production-monitoring?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [7.11 Testing with simulated users](concepts/07-evals/07-11-testing-with-simulated-users.md) | [Handbook](https://www.masterdexter.io/learn/evals-and-reliability/multi-turn-evals?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)

### 8. Guardrails and security

- [8.1 What guardrails are](concepts/08-guardrails-and-security/08-01-what-guardrails-are.md) | [Handbook](https://www.masterdexter.io/learn/evals-and-reliability/guardrails-vs-evaluators?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [8.2 Input guardrails](concepts/08-guardrails-and-security/08-02-input-guardrails.md)
- [8.3 Output guardrails](concepts/08-guardrails-and-security/08-03-output-guardrails.md) | [Handbook](https://www.masterdexter.io/learn/ai-system-design/patterns/guardrail-sandwich?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [8.4 Guardrail sandwich](concepts/08-guardrails-and-security/08-04-guardrail-sandwich.md) | [Handbook](https://www.masterdexter.io/learn/ai-system-design/patterns/guardrail-sandwich?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [8.5 Prompt injection: direct and indirect](concepts/08-guardrails-and-security/08-05-prompt-injection-direct-and-indirect.md) | [Handbook](https://www.masterdexter.io/learn/security-and-governance/prompt-injection?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [8.6 PII and data leakage](concepts/08-guardrails-and-security/08-06-pii-and-data-leakage.md) | [Handbook](https://www.masterdexter.io/learn/security-and-governance/data-leakage-and-pii?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [8.7 Agent permissions and sandboxing](concepts/08-guardrails-and-security/08-07-agent-permissions-and-sandboxing.md) | [Handbook](https://www.masterdexter.io/learn/security-and-governance/agent-permissions-and-sandboxing?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [8.8 Access control in RAG](concepts/08-guardrails-and-security/08-08-access-control-in-rag.md) | [Handbook](https://www.masterdexter.io/learn/security-and-governance/access-control-for-rag-and-agents?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [8.9 Red teaming before launch](concepts/08-guardrails-and-security/08-09-red-teaming-before-launch.md) | [Handbook](https://www.masterdexter.io/learn/security-and-governance/red-teaming?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [8.10 Audit logs](concepts/08-guardrails-and-security/08-10-audit-logs.md) | [Handbook](https://www.masterdexter.io/learn/security-and-governance/audit-logs?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)

### 9. Production

- [9.1 Notebook to production checklist](concepts/09-production/09-01-notebook-to-production-checklist.md) | [Handbook](https://www.masterdexter.io/learn/llmops/notebook-to-production-checklist?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [9.2 Latency: where the time goes](concepts/09-production/09-02-latency-where-the-time-goes.md) | [Handbook](https://www.masterdexter.io/learn/llmops/latency-and-streaming?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [9.3 Streaming in the user interface](concepts/09-production/09-03-streaming-in-the-user-interface.md) | [Handbook](https://www.masterdexter.io/learn/llmops/latency-and-streaming?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [9.4 Caching LLM responses](concepts/09-production/09-04-caching-llm-responses.md) | [Handbook](https://www.masterdexter.io/learn/llmops/semantic-caching?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [9.5 Model routing](concepts/09-production/09-05-model-routing.md) | [Handbook](https://www.masterdexter.io/learn/llmops/model-routing-and-gateways?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [9.6 LLM gateway](concepts/09-production/09-06-llm-gateway.md) | [Handbook](https://www.masterdexter.io/learn/llmops/model-routing-and-gateways?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [9.7 Fallback chain](concepts/09-production/09-07-fallback-chain.md) | [Handbook](https://www.masterdexter.io/learn/ai-system-design/patterns/fallback-chain?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [9.8 Async job queue for long tasks](concepts/09-production/09-08-async-job-queue-for-long-tasks.md) | [Handbook](https://www.masterdexter.io/learn/ai-system-design/patterns/async-job-queue?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [9.9 Batch processing millions of prompts](concepts/09-production/09-09-batch-processing-millions-of-prompts.md) | [Handbook](https://www.masterdexter.io/learn/ai-data-structures-and-algorithms/queues-and-batching?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [9.10 Observability and tracing](concepts/09-production/09-10-observability-and-tracing.md) | [Handbook](https://www.masterdexter.io/learn/llmops/observability-and-tracing?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [9.11 Cost monitoring](concepts/09-production/09-11-cost-monitoring.md) | [Handbook](https://www.masterdexter.io/learn/llmops/cost-monitoring?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [9.12 Rollouts and model upgrades](concepts/09-production/09-12-rollouts-and-model-upgrades.md) | [Handbook](https://www.masterdexter.io/learn/llmops/rollouts-and-model-upgrades?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [9.13 Incident response](concepts/09-production/09-13-incident-response.md) | [Handbook](https://www.masterdexter.io/learn/llmops/incident-response?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [9.14 Scaling from 10 to 10000 users](concepts/09-production/09-14-scaling-from-10-to-10000-users.md) | [Handbook](https://www.masterdexter.io/learn/ai-system-design/capacity-and-cost-modelling?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)

### 10. Data and feedback

- [10.1 Data pipeline for an AI app](concepts/10-data-and-feedback/10-01-data-pipeline-for-an-ai-app.md) | [Handbook](https://www.masterdexter.io/learn/data-for-ai/data-pipelines?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [10.2 Collecting user feedback](concepts/10-data-and-feedback/10-02-collecting-user-feedback.md) | [Handbook](https://www.masterdexter.io/learn/data-for-ai/feedback-collection?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [10.3 Data flywheel](concepts/10-data-and-feedback/10-03-data-flywheel.md) | [Handbook](https://www.masterdexter.io/learn/llmops/data-flywheels?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [10.4 Synthetic data](concepts/10-data-and-feedback/10-04-synthetic-data.md) | [Handbook](https://www.masterdexter.io/learn/data-for-ai/synthetic-data?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [10.5 Versioning data, prompts, indexes and models](concepts/10-data-and-feedback/10-05-versioning-data-prompts-indexes-and-models.md) | [Handbook](https://www.masterdexter.io/learn/data-for-ai/data-versioning?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)

### 11. Changing the model

- [11.1 When to fine-tune](concepts/11-changing-the-model/11-01-when-to-fine-tune.md) | [Handbook](https://www.masterdexter.io/learn/model-adaptation/when-to-fine-tune?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [11.2 LoRA in one picture](concepts/11-changing-the-model/11-02-lora-in-one-picture.md) | [Handbook](https://www.masterdexter.io/learn/model-adaptation/lora-and-qlora?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [11.3 Quantization](concepts/11-changing-the-model/11-03-quantization.md) | [Handbook](https://www.masterdexter.io/learn/model-adaptation/quantization?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [11.4 Distillation](concepts/11-changing-the-model/11-04-distillation.md) | [Handbook](https://www.masterdexter.io/learn/model-adaptation/distillation?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)

### 12. Design patterns

- [12.1 AI system design patterns map](concepts/12-design-patterns/12-01-ai-system-design-patterns-map.md) | [Handbook](https://www.masterdexter.io/learn/ai-system-design/patterns?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [12.2 Exact values pattern](concepts/12-design-patterns/12-02-exact-values-pattern.md) | [Handbook](https://www.masterdexter.io/learn/ai-system-design/patterns/exact-values-pattern?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [12.3 Hybrid fleet](concepts/12-design-patterns/12-03-hybrid-fleet.md) | [Handbook](https://www.masterdexter.io/learn/ai-system-design/patterns/hybrid-fleet?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [12.4 Tool registry and sandbox](concepts/12-design-patterns/12-04-tool-registry-and-sandbox.md) | [Handbook](https://www.masterdexter.io/learn/ai-system-design/patterns/tool-registry-and-sandbox?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [12.5 Retrieve, generate, verify](concepts/12-design-patterns/12-05-retrieve-generate-verify.md)
- [12.6 Router plus specialists](concepts/12-design-patterns/12-06-router-plus-specialists.md) | [Handbook](https://www.masterdexter.io/learn/llmops/model-routing-and-gateways?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [12.7 Cheatsheet: which pattern for which problem](concepts/12-design-patterns/12-07-cheatsheet-which-pattern-for-which-problem.md) | [Handbook](https://www.masterdexter.io/learn/ai-system-design/patterns?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)

### 13. Interview corner

- [13.1 How to answer an AI system design question](concepts/13-interview-corner/13-01-how-to-answer-an-ai-system-design-question.md) | [Handbook](https://www.masterdexter.io/learn/career-and-interviews/ai-system-design-interview?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [13.2 Design RAG over company documents](concepts/13-interview-corner/13-02-design-rag-over-company-documents.md) | [Handbook](https://www.masterdexter.io/learn/career-and-interviews/questions/design-rag-for-internal-docs?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [13.3 Design a semantic cache](concepts/13-interview-corner/13-03-design-a-semantic-cache.md) | [Handbook](https://www.masterdexter.io/learn/career-and-interviews/questions/design-semantic-cache?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [13.4 Cut an LLM bill in half](concepts/13-interview-corner/13-04-cut-an-llm-bill-in-half.md) | [Handbook](https://www.masterdexter.io/learn/career-and-interviews/questions/reduce-llm-cost?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [13.5 Reduce latency for a chat assistant](concepts/13-interview-corner/13-05-reduce-latency-for-a-chat-assistant.md) | [Handbook](https://www.masterdexter.io/learn/career-and-interviews/questions/reduce-chat-latency?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [13.6 Design a customer support agent](concepts/13-interview-corner/13-06-design-a-customer-support-agent.md) | [Handbook](https://www.masterdexter.io/learn/career-and-interviews/questions/design-customer-support-agent?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [13.7 Design text-to-SQL for business users](concepts/13-interview-corner/13-07-design-text-to-sql-for-business-users.md) | [Handbook](https://www.masterdexter.io/learn/career-and-interviews/questions/design-text-to-sql?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [13.8 Design long-term memory for an assistant](concepts/13-interview-corner/13-08-design-long-term-memory-for-an-assistant.md) | [Handbook](https://www.masterdexter.io/learn/career-and-interviews/questions/design-agent-memory?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)

## Part 2: Under the hood

Each page follows one request through a mechanism, step by step.

- [U1 How an LLM picks the next token](under-the-hood/01-how-an-llm-picks-the-next-token.md) | [Handbook](https://www.masterdexter.io/learn/llm-fundamentals/how-an-llm-works?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [U2 How a chat assistant answers your message, from send to streamed reply](under-the-hood/02-how-a-chat-assistant-answers-your-message-from-send-to-streamed-reply.md) | [Handbook](https://www.masterdexter.io/learn/teardowns/chat-assistant-query-path?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [U3 How streaming sends an answer word by word](under-the-hood/03-how-streaming-sends-an-answer-word-by-word.md) | [Handbook](https://www.masterdexter.io/learn/llmops/latency-and-streaming?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [U4 How prompt caching saves money on repeated context](under-the-hood/04-how-prompt-caching-saves-money-on-repeated-context.md) | [Handbook](https://www.masterdexter.io/learn/prompt-and-context-engineering/prompt-caching?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [U5 How the KV cache speeds up generation](under-the-hood/05-how-the-kv-cache-speeds-up-generation.md) | [Handbook](https://www.masterdexter.io/learn/ai-data-structures-and-algorithms/kv-cache?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [U6 How reasoning models spend extra time thinking](under-the-hood/06-how-reasoning-models-spend-extra-time-thinking.md) | [Handbook](https://www.masterdexter.io/learn/llm-fundamentals/reasoning-models?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [U7 How function calling works under the hood](under-the-hood/07-how-function-calling-works-under-the-hood.md) | [Handbook](https://www.masterdexter.io/learn/llm-fundamentals/structured-outputs-and-function-calling?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [U8 How MCP connects an agent to tools and data](under-the-hood/08-how-mcp-connects-an-agent-to-tools-and-data.md) | [Handbook](https://www.masterdexter.io/learn/agents-and-tool-use/model-context-protocol?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [U9 How the A2A protocol lets agents talk to other agents](under-the-hood/09-how-the-a2a-protocol-lets-agents-talk-to-other-agents.md)
- [U10 How an embedding turns text into numbers you can search](under-the-hood/10-how-an-embedding-turns-text-into-numbers-you-can-search.md) | [Handbook](https://www.masterdexter.io/learn/retrieval-and-rag/embedding-model-selection?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [U11 How a vector index (HNSW) finds neighbours fast](under-the-hood/11-how-a-vector-index-hnsw-finds-neighbours-fast.md) | [Handbook](https://www.masterdexter.io/learn/retrieval-and-rag/vector-index-internals?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [U12 How a reranker reorders search results](under-the-hood/12-how-a-reranker-reorders-search-results.md) | [Handbook](https://www.masterdexter.io/learn/retrieval-and-rag/reranking?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [U13 How AI web search with citations works](under-the-hood/13-how-ai-web-search-with-citations-works.md) | [Handbook](https://www.masterdexter.io/learn/teardowns/answer-engine?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [U14 How a deep research agent plans, searches and writes](under-the-hood/14-how-a-deep-research-agent-plans-searches-and-writes.md) | [Handbook](https://www.masterdexter.io/learn/retrieval-and-rag/agentic-rag?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [U15 How a coding agent reads a repo, edits code and runs tests](under-the-hood/15-how-a-coding-agent-reads-a-repo-edits-code-and-runs-tests.md) | [Handbook](https://www.masterdexter.io/learn/agents-and-tool-use/coding-agents?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [U16 How a computer-use agent sees the screen and clicks](under-the-hood/16-how-a-computer-use-agent-sees-the-screen-and-clicks.md) | [Handbook](https://www.masterdexter.io/learn/agents-and-tool-use/computer-use-agents?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [U17 How a voice agent handles interruptions and turn-taking](under-the-hood/17-how-a-voice-agent-handles-interruptions-and-turn-taking.md) | [Handbook](https://www.masterdexter.io/learn/agents-and-tool-use/voice-agents?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [U18 How AI memory features remember you across chats](under-the-hood/18-how-ai-memory-features-remember-you-across-chats.md) | [Handbook](https://www.masterdexter.io/learn/agents-and-tool-use/agent-memory?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [U19 How text-to-SQL turns a question into a query](under-the-hood/19-how-text-to-sql-turns-a-question-into-a-query.md) | [Handbook](https://www.masterdexter.io/learn/career-and-interviews/questions/design-text-to-sql?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [U20 How an LLM judge grades an answer](under-the-hood/20-how-an-llm-judge-grades-an-answer.md) | [Handbook](https://www.masterdexter.io/learn/evals-and-reliability/check-your-llm-judge?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [U21 How prompt injection hides in a web page or email](under-the-hood/21-how-prompt-injection-hides-in-a-web-page-or-email.md) | [Handbook](https://www.masterdexter.io/learn/security-and-governance/prompt-injection?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [U22 How semantic caching matches similar questions](under-the-hood/22-how-semantic-caching-matches-similar-questions.md) | [Handbook](https://www.masterdexter.io/learn/llmops/semantic-caching?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [U23 How a model router picks the cheapest model that works](under-the-hood/23-how-a-model-router-picks-the-cheapest-model-that-works.md) | [Handbook](https://www.masterdexter.io/learn/llmops/model-routing-and-gateways?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [U24 How LoRA adapters are served on one base model](under-the-hood/24-how-lora-adapters-are-served-on-one-base-model.md) | [Handbook](https://www.masterdexter.io/learn/model-adaptation/serving-adapters?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [U25 How speculative decoding makes generation faster](under-the-hood/25-how-speculative-decoding-makes-generation-faster.md) | [Handbook](https://www.masterdexter.io/learn/llmops/inference-optimization?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [U26 How a multimodal model reads an image or PDF](under-the-hood/26-how-a-multimodal-model-reads-an-image-or-pdf.md) | [Handbook](https://www.masterdexter.io/learn/llm-fundamentals/multimodal-models?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)

## Part 3: Which one to choose

Each page compares two or three options and ends with when to pick which.

- [C1 RAG vs fine-tuning](which-one-to-choose/01-rag-vs-fine-tuning.md) | [Handbook](https://www.masterdexter.io/learn/compare/rag-vs-fine-tuning?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [C2 RAG vs long context](which-one-to-choose/02-rag-vs-long-context.md) | [Handbook](https://www.masterdexter.io/learn/prompt-and-context-engineering/long-context-vs-retrieval?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [C3 Prompt engineering vs context engineering](which-one-to-choose/03-prompt-engineering-vs-context-engineering.md) | [Handbook](https://www.masterdexter.io/learn/prompt-and-context-engineering/context-engineering?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [C4 Workflow vs agent](which-one-to-choose/04-workflow-vs-agent.md) | [Handbook](https://www.masterdexter.io/learn/agents-and-tool-use/workflows-vs-agents?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [C5 Single agent vs multi-agent](which-one-to-choose/05-single-agent-vs-multi-agent.md) | [Handbook](https://www.masterdexter.io/learn/agents-and-tool-use/multi-agent-systems?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [C6 MCP vs function calling](which-one-to-choose/06-mcp-vs-function-calling.md) | [Handbook](https://www.masterdexter.io/learn/compare/mcp-vs-function-calling?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [C7 MCP vs A2A](which-one-to-choose/07-mcp-vs-a2a.md)
- [C8 Keyword search (BM25) vs vector search vs hybrid](which-one-to-choose/08-keyword-search-bm25-vs-vector-search-vs-hybrid.md) | [Handbook](https://www.masterdexter.io/learn/retrieval-and-rag/hybrid-search?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [C9 RAG vs GraphRAG](which-one-to-choose/09-rag-vs-graphrag.md) | [Handbook](https://www.masterdexter.io/learn/retrieval-and-rag/graphrag?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [C10 Agent memory vs RAG](which-one-to-choose/10-agent-memory-vs-rag.md) | [Handbook](https://www.masterdexter.io/learn/agents-and-tool-use/agent-memory?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [C11 Chunk by size vs chunk by structure](which-one-to-choose/11-chunk-by-size-vs-chunk-by-structure.md) | [Handbook](https://www.masterdexter.io/learn/retrieval-and-rag/chunking-strategies?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [C12 Postgres with pgvector vs a dedicated vector database](which-one-to-choose/12-postgres-with-pgvector-vs-a-dedicated-vector-database.md) | [Handbook](https://www.masterdexter.io/learn/retrieval-and-rag/vector-databases?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [C13 pgvector vs Qdrant vs Pinecone](which-one-to-choose/13-pgvector-vs-qdrant-vs-pinecone.md) | [Handbook](https://www.masterdexter.io/learn/compare/pgvector-vs-qdrant-vs-pinecone?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [C14 LangGraph vs CrewAI vs Microsoft Agent Framework](which-one-to-choose/14-langgraph-vs-crewai-vs-microsoft-agent-framework.md) | [Handbook](https://www.masterdexter.io/learn/compare/langgraph-vs-crewai-vs-microsoft-agent-framework?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [C15 LlamaIndex vs LangChain](which-one-to-choose/15-llamaindex-vs-langchain.md) | [Handbook](https://www.masterdexter.io/learn/compare/llamaindex-vs-langchain?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [C16 vLLM vs SGLang vs Ollama](which-one-to-choose/16-vllm-vs-sglang-vs-ollama.md) | [Handbook](https://www.masterdexter.io/learn/compare/vllm-vs-sglang-vs-ollama?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [C17 Hosted API vs self-hosted model](which-one-to-choose/17-hosted-api-vs-self-hosted-model.md) | [Handbook](https://www.masterdexter.io/learn/compare/hosted-vs-self-hosted-llms?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [C18 Open-weight vs closed models](which-one-to-choose/18-open-weight-vs-closed-models.md) | [Handbook](https://www.masterdexter.io/learn/llm-fundamentals/model-families?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [C19 Reasoning model vs standard model](which-one-to-choose/19-reasoning-model-vs-standard-model.md) | [Handbook](https://www.masterdexter.io/learn/llm-fundamentals/reasoning-models?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [C20 Small model vs large model](which-one-to-choose/20-small-model-vs-large-model.md) | [Handbook](https://www.masterdexter.io/learn/llm-fundamentals/choosing-a-model?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [C21 Full fine-tuning vs LoRA](which-one-to-choose/21-full-fine-tuning-vs-lora.md) | [Handbook](https://www.masterdexter.io/learn/model-adaptation/lora-and-qlora?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [C22 Full precision vs quantized model](which-one-to-choose/22-full-precision-vs-quantized-model.md) | [Handbook](https://www.masterdexter.io/learn/model-adaptation/quantization?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [C23 Guardrails vs evals](which-one-to-choose/23-guardrails-vs-evals.md) | [Handbook](https://www.masterdexter.io/learn/evals-and-reliability/guardrails-vs-evaluators?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [C24 LLM judge vs human review](which-one-to-choose/24-llm-judge-vs-human-review.md) | [Handbook](https://www.masterdexter.io/learn/evals-and-reliability/check-your-llm-judge?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [C25 Offline evals vs online evals](which-one-to-choose/25-offline-evals-vs-online-evals.md) | [Handbook](https://www.masterdexter.io/learn/evals-and-reliability/online-evals-and-ab-tests?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [C26 Exact cache vs semantic cache](which-one-to-choose/26-exact-cache-vs-semantic-cache.md) | [Handbook](https://www.masterdexter.io/learn/llmops/semantic-caching?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [C27 Real-time vs batch inference](which-one-to-choose/27-real-time-vs-batch-inference.md) | [Handbook](https://www.masterdexter.io/learn/ai-data-structures-and-algorithms/queues-and-batching?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [C28 Sync request vs async job for agents](which-one-to-choose/28-sync-request-vs-async-job-for-agents.md) | [Handbook](https://www.masterdexter.io/learn/ai-system-design/patterns/async-job-queue?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [C29 Coding agent in your editor vs background coding agent](which-one-to-choose/29-coding-agent-in-your-editor-vs-background-coding-agent.md) | [Handbook](https://www.masterdexter.io/learn/agents-and-tool-use/coding-agents?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [C30 Chatbot vs copilot vs agent](which-one-to-choose/30-chatbot-vs-copilot-vs-agent.md) | [Handbook](https://www.masterdexter.io/learn/ai-system-design/reference/copilot?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)

## Part 4: Inside real AI products

How real companies built their AI systems, each page written from the company's own public source, which is linked at the top of the page.

- [P1 How Anthropic built a multi-agent research system](inside-real-ai-products/01-how-anthropic-built-a-multi-agent-research-system.md) | [Handbook](https://www.masterdexter.io/learn/agents-and-tool-use/multi-agent-systems?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [P2 How contextual retrieval improves RAG](inside-real-ai-products/02-how-contextual-retrieval-improves-rag.md) | [Handbook](https://www.masterdexter.io/learn/retrieval-and-rag/chunking-strategies?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [P3 How Anthropic thinks about context for agents](inside-real-ai-products/03-how-anthropic-thinks-about-context-for-agents.md) | [Handbook](https://www.masterdexter.io/learn/prompt-and-context-engineering/context-engineering?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [P4 How Shopify built Sidekick, an agent for merchants](inside-real-ai-products/04-how-shopify-built-sidekick-an-agent-for-merchants.md) | [Handbook](https://www.masterdexter.io/learn/evals-and-reliability/check-your-llm-judge?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [P5 How LinkedIn built its Hiring Assistant agent](inside-real-ai-products/05-how-linkedin-built-its-hiring-assistant-agent.md) | [Handbook](https://www.masterdexter.io/learn/agents-and-tool-use/multi-agent-systems?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [P6 How LinkedIn's GenAI app stack grew to support agents](inside-real-ai-products/06-how-linkedin-s-genai-app-stack-grew-to-support-agents.md) | [Handbook](https://www.masterdexter.io/learn/ai-system-design/reference/agent-platform?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [P7 How Uber's QueryGPT writes SQL from a question](inside-real-ai-products/07-how-uber-s-querygpt-writes-sql-from-a-question.md) | [Handbook](https://www.masterdexter.io/learn/career-and-interviews/questions/design-text-to-sql?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [P8 How Uber's GenAI Gateway sits in front of every LLM call](inside-real-ai-products/08-how-uber-s-genai-gateway-sits-in-front-of-every-llm-call.md) | [Handbook](https://www.masterdexter.io/learn/llmops/model-routing-and-gateways?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [P9 How Uber improved RAG with agents](inside-real-ai-products/09-how-uber-improved-rag-with-agents.md) | [Handbook](https://www.masterdexter.io/learn/retrieval-and-rag/agentic-rag?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [P10 How Uber built its legal redlining agent for contract negotiations](inside-real-ai-products/10-how-uber-built-its-redlining-agent.md) | [Handbook](https://www.masterdexter.io/learn/agents-and-tool-use/human-in-the-loop?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [P11 How Michelangelo moved from predictive ML to generative AI](inside-real-ai-products/11-how-michelangelo-moved-from-predictive-ml-to-generative-ai.md)
- [P12 How DoorDash answers delivery-driver support with RAG and guardrails](inside-real-ai-products/12-how-doordash-answers-delivery-driver-support-with-rag-and-guardrails.md) | [Handbook](https://www.masterdexter.io/learn/ai-system-design/reference/customer-support-assistant?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [P13 How DoorDash tests its chatbot with a simulator](inside-real-ai-products/13-how-doordash-tests-its-chatbot-with-a-simulator.md) | [Handbook](https://www.masterdexter.io/learn/evals-and-reliability/multi-turn-evals?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [P14 How Pinterest built text-to-SQL](inside-real-ai-products/14-how-pinterest-built-text-to-sql.md) | [Handbook](https://www.masterdexter.io/learn/career-and-interviews/questions/design-text-to-sql?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [P15 How Swiggy's Hermes grew from text-to-SQL into a data analyst](inside-real-ai-products/15-how-swiggy-s-hermes-grew-from-text-to-sql-into-a-data-analyst.md) | [Handbook](https://www.masterdexter.io/learn/career-and-interviews/questions/design-text-to-sql?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [P16 How Swiggy built a support agent](inside-real-ai-products/16-how-swiggy-built-a-support-agent.md) | [Handbook](https://www.masterdexter.io/learn/ai-system-design/reference/customer-support-assistant?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [P17 How Razorpay's multi-agent system finds the root cause of incidents](inside-real-ai-products/17-how-razorpay-s-multi-agent-system-finds-the-root-cause-of-incidents.md) | [Handbook](https://www.masterdexter.io/learn/agents-and-tool-use/multi-agent-systems?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [P18 How Notion runs vector search](inside-real-ai-products/18-how-notion-runs-vector-search.md) | [Handbook](https://www.masterdexter.io/learn/retrieval-and-rag/vector-databases?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [P19 How Cursor indexes a codebase securely](inside-real-ai-products/19-how-cursor-indexes-a-codebase-securely.md) | [Handbook](https://www.masterdexter.io/learn/agents-and-tool-use/coding-agents?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [P20 How GitHub Copilot finds the right code](inside-real-ai-products/20-how-github-copilot-finds-the-right-code.md) | [Handbook](https://www.masterdexter.io/learn/retrieval-and-rag/embedding-model-selection?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [P21 How GitHub Copilot's agentic memory works](inside-real-ai-products/21-how-github-copilot-s-agentic-memory-works.md) | [Handbook](https://www.masterdexter.io/learn/agents-and-tool-use/agent-memory?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [P22 How Spotify's background coding agent Honk opens pull requests](inside-real-ai-products/22-how-spotify-s-background-coding-agent-honk-opens-pull-requests.md) | [Handbook](https://www.masterdexter.io/learn/teardowns/coding-agent?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [P23 How Airbnb migrated thousands of test files with LLMs](inside-real-ai-products/23-how-airbnb-migrated-thousands-of-test-files-with-llms.md) | [Handbook](https://www.masterdexter.io/learn/agents-and-tool-use/coding-agents?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [P24 How Perplexity's answer engine searches the web](inside-real-ai-products/24-how-perplexity-s-answer-engine-searches-the-web.md) | [Handbook](https://www.masterdexter.io/learn/teardowns/answer-engine?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [P25 How Netflix uses one foundation model for recommendations](inside-real-ai-products/25-how-netflix-uses-one-foundation-model-for-recommendations.md)
- [P26 How Instacart's Maple runs millions of LLM prompts in batch](inside-real-ai-products/26-how-instacart-s-maple-runs-millions-of-llm-prompts-in-batch.md) | [Handbook](https://www.masterdexter.io/learn/ai-system-design/patterns/async-job-queue?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [P27 How Instacart rebuilt search query understanding with LLMs](inside-real-ai-products/27-how-instacart-rebuilt-search-query-understanding-with-llms.md) | [Handbook](https://www.masterdexter.io/learn/retrieval-and-rag/query-rewriting?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [P28 How Duolingo makes lessons with LLMs and experts](inside-real-ai-products/28-how-duolingo-makes-lessons-with-llms-and-experts.md) | [Handbook](https://www.masterdexter.io/learn/prompt-and-context-engineering/production-prompting?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [P29 How Stripe built agents for financial compliance](inside-real-ai-products/29-how-stripe-built-agents-for-financial-compliance.md) | [Handbook](https://www.masterdexter.io/learn/agents-and-tool-use/human-in-the-loop?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)
- [P30 How OpenAI's file search tool chunks and searches your files](inside-real-ai-products/30-how-openai-s-file-search-tool-chunks-and-searches-your-files.md) | [Handbook](https://www.masterdexter.io/learn/retrieval-and-rag/chunking-strategies?utm_source=github&utm_medium=readme&utm_campaign=ai-engineer-hq)

## Go deeper

- [The free AI engineer handbook](https://www.masterdexter.io/learn): longer chapters on every part of this guide
- [AI Engineer HQ core repo](https://github.com/hemansnation/AI-Engineer-Headquarters): the open AI engineering roadmap and resources
- [AI Engineer HQ](https://www.masterdexter.io/ai-engineer-hq): the live cohort where builders take a real project from the problem statement to deployment
- [Newsletter](https://www.masterdexter.io/newsletter): new pages from this guide each week

## License

[ADD: licence, decided before the repo goes public. The strategy file suggests CC BY-NC-ND 4.0 for the pages and MIT for any code.]

Diagrams and pages by Himanshu Ramchandani.
