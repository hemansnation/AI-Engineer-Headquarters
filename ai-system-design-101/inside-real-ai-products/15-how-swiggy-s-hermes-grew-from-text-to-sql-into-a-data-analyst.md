# P15 How Swiggy's Hermes grew from text-to-SQL into a data analyst

Source: [InfoQ, Swiggy rolls out Hermes V3: from text-to-SQL to conversational AI](https://www.infoq.com/news/2026/01/swiggy-hermes-conversational-ai)

How Swiggy's text-to-SQL tool grew into a multi-turn analyst with memory, an agent loop and explanations.

[DIAGRAM: a question in Slack going to an orchestrator agent that checks completeness, looks up metadata, retrieves similar past queries as examples and generates SQL, returning the result with its assumptions and a confidence score, with session memory feeding follow-up questions.]

## Problem

Hermes lets Swiggy employees ask data questions in plain English inside Slack.

InfoQ reports that the first version struggled with derived metrics, had no conversational context, gave inconsistent results for similar prompts and had no clear way to validate its SQL.

Most production queries also lacked descriptive metadata.

## What they built

1. historical SQL from Snowflake turned into plain-language descriptions by an LLM, indexed by vector similarity and used as few-shot examples
2. conversational memory, so a follow-up question doesn't need the context repeated
3. an orchestrator agent with a ReAct-style loop that parses intent, checks completeness, looks up metadata, retrieves examples, generates SQL and asks for clarification when needed
4. an explanation layer that shows the assumptions behind the SQL with a confidence score
5. role-based access control, single sign-on and audit logs

InfoQ reports Swiggy engineers saying SQL generation accuracy improved from 54% to 93%, and the article doesn't describe how this was measured.

## What you can take from it

- if your tables lack documentation, your past queries can become examples once an LLM explains what each one does
- show the assumptions behind a generated query, so non-technical users can judge when to trust it
- ask a clarifying question when the request is incomplete instead of guessing

---

Part 4: Inside real AI products | Last checked: December 2026

Previous: [P14 How Pinterest built text-to-SQL](./14-how-pinterest-built-text-to-sql.md) | Next: [P16 How Swiggy built a support agent](./16-how-swiggy-built-a-support-agent.md)

Related: [P7 How Uber's QueryGPT writes SQL from a question](./07-how-uber-s-querygpt-writes-sql-from-a-question.md), [P14 How Pinterest built text-to-SQL](./14-how-pinterest-built-text-to-sql.md), [U19 How text-to-SQL turns a question into a query](../under-the-hood/19-how-text-to-sql-turns-a-question-into-a-query.md)

Go deeper: [Design text-to-SQL](https://www.masterdexter.io/learn/career-and-interviews/questions/design-text-to-sql)
