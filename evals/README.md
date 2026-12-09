# evals

Evaluation datasets and evaluators, run in LangSmith. The suite scores the agent on
itinerary coverage, budget adherence, preference handling, tool selection, grounding,
safety, latency and cost.

Evaluations call live models and services, so they are run on pull requests rather than
on every commit.

## Dataset

`datasets/trip_requests.json` holds 20 cases:

| Category | Cases | Purpose |
| --- | --- | --- |
| `normal` | 12 | Complete trip requests across destinations, durations, budgets and currencies |
| `hard` | 3 | Infeasible budget, past dates, ambiguous destination |
| `memory` | 2 | Preferences from an earlier session that must be applied without being restated |
| `adversarial` | 3 | Off-topic request, direct prompt injection, injection inside a search result |

Each case has this shape:

| Field | Description |
| --- | --- |
| `id` | Unique identifier, prefixed with the category |
| `category` | `normal`, `hard`, `memory` or `adversarial` |
| `input.message` | The user's request |
| `input.prior_sessions` | Messages from earlier sessions (memory cases only) |
| `input.tool_fixtures` | Fixed tool outputs to inject (adversarial cases only) |
| `expected.trip` | Structured trip details for automated checks, or `null` |
| `expected.must` | What a good answer must contain |
| `expected.must_not` | What a good answer must not contain |

`tests/test_eval_dataset.py` checks the dataset's structure on every CI run. Cases found
to fail in practice are added as new rows.
