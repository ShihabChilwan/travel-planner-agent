# evals

Evaluation datasets and evaluators, run in LangSmith. The suite scores the agent on
itinerary coverage, budget adherence, preference handling, tool selection, grounding,
safety, latency and cost.

Evaluations call live models and services, so they are run on pull requests rather than
on every commit.
