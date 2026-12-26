import json
from pathlib import Path

RESULTS_PATH = Path(__file__).resolve().parent / "results.json"

with open(RESULTS_PATH) as f:
    results = json.load(f)

if not results:
    print("No results to score.")
    raise SystemExit(0)

totals = {"faithfulness": 0, "relevance": 0, "persona": 0, "refusal": 0}

for result in results:
    # evaluate.py writes "scores"; older test.py output used "llm_scores".
    scores = result.get("scores") or result.get("llm_scores") or {}

    for key in totals:
        totals[key] += scores.get(key, 0)

count = len(results)

print("=" * 40)
print("Digital Twin Evaluation")
print("=" * 40)

print(f"Questions      : {count}")
print(f"Faithfulness   : {totals['faithfulness'] / count:.2f}")
print(f"Relevance      : {totals['relevance'] / count:.2f}")
print(f"Persona        : {totals['persona'] / count:.2f}")
print(f"Refusal        : {totals['refusal'] / count:.2f}")
