# C25 Offline evals vs online evals

Whether to test a change on a fixed dataset before release or measure it on live traffic after.

[DIAGRAM: A fixed eval set feeding a CI gate that blocks a release, and live traffic feeding sampled scoring, user feedback and an A/B test after the release, with failures flowing back into the eval set.]

Offline evals run your system on a fixed dataset before release, so you can compare 2 versions on the same examples and block a change that makes things worse.

Online evals measure the system on live traffic, with scores on sampled production responses, user feedback or an A/B test between versions.

Offline evals only test what is in your dataset and online evals see real users only after the change reaches them, so you need offline evals to stop known failures and online evals to find new ones.

## How they differ

| | Offline evals | Online evals |
|---|---|---|
| Data | a fixed eval set | live traffic |
| When | before release, in CI | after release |
| Finds | regressions on known cases | new failures and real user impact |
| Risk | the dataset drifts away from real use | users see the bad version first |

## Pick offline evals when

- you are about to change a prompt, model or retrieval step
- a bad output is costly enough that it must be caught before users see it

## Pick online evals when

- you need to confirm a change improves real behaviour, like task completion
- you want to find questions your eval set doesn't cover yet

## You can use both

Failures you find online become new examples in your offline eval set, so each release is tested against the problems real users already hit.

---

Part 3: Which one to choose | Last checked: December 2026

Previous: [C24 LLM judge vs human review](./24-llm-judge-vs-human-review.md) | Next: [C26 Exact cache vs semantic cache](./26-exact-cache-vs-semantic-cache.md)

Related: [7.7 Building an eval set](../concepts/07-evals/07-07-building-an-eval-set.md), [7.10 Evals in CI: blocking a bad release](../concepts/07-evals/07-10-evals-in-ci-blocking-a-bad-release.md), [10.3 Data flywheel](../concepts/10-data-and-feedback/10-03-data-flywheel.md)

Go deeper: [Online evals and A/B tests](https://www.masterdexter.io/learn/evals-and-reliability/online-evals-and-ab-tests)
