# P7 How Uber's QueryGPT writes SQL from a question

Source: [Uber Engineering blog, QueryGPT: natural language to SQL using generative AI](https://www.uber.com/blog/query-gpt)

How Uber narrows a huge warehouse down to the right tables and columns before an LLM writes the SQL.

[DIAGRAM: a question going to an intent agent that picks a workspace, a table agent that proposes tables the user can edit, a column prune agent that drops irrelevant columns, and then the LLM generating SQL with an explanation.]

## Problem

Uber reports about 1.2 million interactive queries a month on its data platform, and estimates each one takes about 10 minutes to write, because you need both SQL and knowledge of Uber's data models.

The first version used plain similarity search over SQL samples and schemas, and accuracy dropped as more tables were added, partly because some schemas had over 200 columns.

## What they built

1. workspaces, curated sets of tables and SQL samples for a business domain such as Mobility or Ads
2. an intent agent that maps the question to workspaces, which narrows retrieval
3. a table agent that picks tables and lets the user confirm or edit them
4. a column prune agent that removes irrelevant columns to cut tokens, cost and latency
5. SQL generation with an explanation, tested on a golden set of real questions labelled with intent, tables and reference SQL

Uber reports about 300 daily active users in a limited release, and that about 78% of users said the generated queries saved time compared with writing SQL from scratch.

## What you can take from it

- split the work into small classification steps before generation, which Uber found LLMs handle well
- let the user check the selected tables, because table choice is where Uber saw frequent errors
- test each step on its own by feeding it the correct intent and tables, so you know which step failed

---

Part 4: Inside real AI products | Last checked: December 2026

Previous: [P6 How LinkedIn's GenAI app stack grew to support agents](./06-how-linkedin-s-genai-app-stack-grew-to-support-agents.md) | Next: [P8 How Uber's GenAI Gateway sits in front of every LLM call](./08-how-uber-s-genai-gateway-sits-in-front-of-every-llm-call.md)

Related: [U19 How text-to-SQL turns a question into a query](../under-the-hood/19-how-text-to-sql-turns-a-question-into-a-query.md), [13.7 Design text-to-SQL for business users](../concepts/13-interview-corner/13-07-design-text-to-sql-for-business-users.md), [P14 How Pinterest built text-to-SQL](./14-how-pinterest-built-text-to-sql.md)

Go deeper: [Design text-to-SQL](https://www.masterdexter.io/learn/career-and-interviews/questions/design-text-to-sql)
