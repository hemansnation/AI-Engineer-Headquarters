# P14 How Pinterest built text-to-SQL

Source: [Pinterest Engineering blog, How we built text-to-SQL at Pinterest](https://medium.com/pinterest-engineering/how-we-built-text-to-sql-at-pinterest-30bad30dabff)

How Pinterest uses retrieval to find the right tables before an LLM writes the SQL.

[DIAGRAM: offline, LLM-written summaries of tables and of past queries embedded into an OpenSearch index, and online, the user's question searched against both, results combined per table, an LLM picking the top tables, the user confirming them, and SQL streamed back.]

## Problem

Pinterest's data users had to find the right tables among hundreds of thousands and then write correct SQL.

The first version, inside Pinterest's Querybook tool, needed the user to pick the tables themselves.

## What they built

1. a prompt with the question, the SQL dialect and the table schemas, plus low-cardinality column values so filters use real values like 'WEB' instead of 'web'
2. LLM-written summaries of each top-tier table and of past sample queries, embedded in a vector index
3. search over both indices, with table summaries weighted more than query summaries
4. an LLM that picks the top tables from the candidates, which the user confirms before SQL is generated

Pinterest reports that first-shot acceptance of generated SQL rose from 20% to above 40%, and that the table search hit rate was 40% without table documentation in the embeddings, rising to 90% as documentation was weighted in.

## What you can take from it

- write descriptions for your tables, because Pinterest's table search depended heavily on that documentation
- test on your own warehouse, since Pinterest found the Spider benchmark much easier than real user questions
- validate the generated SQL before you show it, which Pinterest lists as a next step because its version returned SQL without validation

---

Part 4: Inside real AI products | Last checked: December 2026

Previous: [P13 How DoorDash tests its chatbot with a simulator](./13-how-doordash-tests-its-chatbot-with-a-simulator.md) | Next: [P15 How Swiggy's Hermes grew from text-to-SQL into a data analyst](./15-how-swiggy-s-hermes-grew-from-text-to-sql-into-a-data-analyst.md)

Related: [U19 How text-to-SQL turns a question into a query](../under-the-hood/19-how-text-to-sql-turns-a-question-into-a-query.md), [P7 How Uber's QueryGPT writes SQL from a question](./07-how-uber-s-querygpt-writes-sql-from-a-question.md), [13.7 Design text-to-SQL for business users](../concepts/13-interview-corner/13-07-design-text-to-sql-for-business-users.md)

Go deeper: [Design text-to-SQL](https://www.masterdexter.io/learn/career-and-interviews/questions/design-text-to-sql)
