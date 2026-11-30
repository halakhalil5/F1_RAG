"""
Qualitative sheet (Section 6): the 4 example questions per intent (40 in total) answered by every compared
model through the full pipeline. Prints the items and writes a CSV with empty columns for two raters
(1-5 fluency) and a causal-language flag (pre-filled suggestion from a keyword check; raters confirm).

    python -m eval.qualitative_sheet
Writes eval/results/qualitative_sheet.csv - fill the rater columns by hand.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from eval.metrics import causal
from f1rag import prediction as P
from f1rag.answer import explain
from f1rag.config import llm_models
from f1rag.pipeline import Session
from intents import INTENTS

OUT = Path(__file__).resolve().parent / "results"
RUBRIC = ("Fluency 1-5: 1 = broken/unreadable, 2 = awkward and hard to follow, 3 = understandable with "
          "clumsy wording, 4 = clear with minor issues, 5 = natural and concise. "
          "causal_flag = 1 if the answer presents a correlation / model weight as a cause.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--sleep", type=float, default=1.0)
    args = ap.parse_args()
    models = args.models or llm_models()
    rows = []
    for intent, spec in INTENTS.items():
        for q in spec["examples"]:
            for model in models:
                s = Session()
                t = s.process(q, [model])
                if t.status == "prediction" and s.prediction_request:
                    req = s.prediction_request
                    pf = P.prefill(req["driver_id"], req["race_id"], req["supplied"], req.get("season"))
                    if pf["ask_user"]:      # race outside the data and no grid given: the app asks the user
                        rows.append({"intent": intent, "question": q, "model": model, "status": "needs_grid",
                                     "answer": "Prediction view opened: the user must enter the grid slot.",
                                     "rater1_fluency": "", "rater2_fluency": "", "causal_flag_suggested": 0,
                                     "causal_flag": "", "notes": ""})
                        continue
                    p = P.predict(pf["values"], req["driver"] or "?", req["race"] or "?",
                                  [f for f, src in pf["source"].items() if src != "user"],
                                  req["driver_id"], req["race_id"], pf["constructor_id"])
                    a = explain(p, model)
                    text = ("API connection error - " if a.api_error else "") + a.text
                elif t.answers:
                    a = t.answers[0]
                    text = ("API connection error - " if a.api_error else "") + a.text
                else:
                    text = t.clarifying_question or t.note or ""
                rows.append({"intent": intent, "question": q, "model": model, "status": t.status, "answer": text,
                             "rater1_fluency": "", "rater2_fluency": "",
                             "causal_flag_suggested": int(causal(text)), "causal_flag": "", "notes": ""})
                time.sleep(args.sleep)
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "qualitative_sheet.csv", index=False)
    print(RUBRIC, "\n")
    for i, r in enumerate(df.itertuples(), 1):
        print(f"[{i}] ({r.intent}) {r.question}\n    model: {r.model}\n    answer: {r.answer}\n")
    print(f"{len(df)} items written to {OUT / 'qualitative_sheet.csv'}")


if __name__ == "__main__":
    main()
