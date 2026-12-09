# evals

The evaluation dataset and evaluators, run in LangSmith. They measure how good the
agent's answers are: itinerary coverage, budget, preferences, tool choice, grounding,
safety, latency and cost.

Unlike tests, evals call real models, cost money and give scores rather than pass/fail.
The dataset is written before the agent, so every milestone is measured against the same requests.
