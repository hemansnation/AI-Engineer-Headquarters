# P28 How Duolingo makes lessons with LLMs and experts

Source: [Duolingo blog, How Duolingo uses AI to create lessons faster](https://blog.duolingo.com/large-language-model-duolingo-lessons), published in June 2023

How Duolingo's learning designers fill in a prompt template, get draft exercises from an LLM, and pick and edit the ones that reach learners.

[DIAGRAM: a learning designer's lesson plan and automatic fields filling a prompt template with fixed and variable rules, the LLM returning 10 draft exercises, and the designer choosing 3 and editing them before they go into the app.]

## Problem

The post says building and updating courses takes a lot of time, most courses got new content only a few times a year, and every exercise was written, reviewed and edited by people.

## What they built

1. a learning designer plans the lesson's theme, grammar, vocabulary and exercise types
2. a prompt template with fixed rules for an exercise type, like the number of answer options and a character limit, and variable rules that change per exercise, like the difficulty level and grammar focus
3. some fields are filled automatically, such as language, level and theme, and the designer fills in the exercise type and grammar focus
4. the model returns 10 exercises in seconds, and the designer picks 3 and edits them before they go into the app

The post says Duolingo's teaching experts always have the final say on what learners see.

## What you can take from it

- split your prompt into fixed rules and filled-in variables, so experts change the variables and not the whole prompt
- generate more drafts than you need and let an expert choose, when quality matters more than full automation
- fill the fields you can from your own data in code, so the expert only decides what needs judgment

---

Part 4: Inside real AI products | Last checked: December 2026

Previous: [P27 How Instacart rebuilt search query understanding with LLMs](./27-how-instacart-rebuilt-search-query-understanding-with-llms.md) | Next: [P29 How Stripe built agents for financial compliance](./29-how-stripe-built-agents-for-financial-compliance.md)

Related: [3.2 Prompt templates and variables](../concepts/03-prompts-and-structured-output/03-02-prompt-templates-and-variables.md), [6.9 Human approval steps](../concepts/06-agents-and-tools/06-09-human-approval-steps.md), [C30 Chatbot vs copilot vs agent](../which-one-to-choose/30-chatbot-vs-copilot-vs-agent.md)

Go deeper: [Production prompting](https://www.masterdexter.io/learn/prompt-and-context-engineering/production-prompting)
