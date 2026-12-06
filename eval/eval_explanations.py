"""
Driver-and-race explanation cases (Section 6): >= 5 cases incl. a predicted podium and a predicted non-podium.
For every model: explanation fidelity (features named vs top local SHAP contributions), causal-language flag,
latency and tokens.

    python -m eval.eval_explanations
    python -m eval.eval_explanations --rescore    # re-grade the saved explanations.csv texts (no API calls)
Writes eval/results/explanations.csv and explanations_summary.md
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from eval.eval_llm import md_table
from eval.metrics import causal, faithful, fidelity
from f1rag import prediction as P
from f1rag.answer import explain, explain_context
from f1rag.config import llm_models
from f1rag.entities import extract

OUT = Path(__file__).resolve().parent / "results"

CASES = [   # chat-style requests, resolved by the real entity extractor
    "Predict Verstappen at the 2023 Bahrain Grand Prix",
    "Predict Piastri at the 2024 Italian Grand Prix",
    "Predict Norris at the 2024 Miami Grand Prix",
    "Predict Albon at the 2023 British Grand Prix",
    "Predict Sargeant at the 2024 Bahrain Grand Prix",
    "Predict Leclerc at the 2024 Monaco Grand Prix",
]


def predictions():
    out = []
    for q in CASES:
        e = extract(q, "podium_prediction", {})
        d, r = e.values.get("driver"), e.values.get("race")
        pf = P.prefill(d, r)
        p = P.predict(pf["values"], e.names.get("driver"), e.names.get("race"),
                      [f for f, s in pf["source"].items() if s != "user"], d, r, pf["constructor_id"])
        out.append((q, p))
    labels = {p.label for _, p in out}
    assert labels == {"podium", "no podium"}, f"cases must include both classes, got {labels}"
    return out


def summarise(df: pd.DataFrame) -> None:
    df.to_csv(OUT / "explanations.csv", index=False)
    ok = df[~df.api_error]
    summ = ok.groupby("model").agg(cases=("case", "count"), fidelity_top3_recall=("top_k_recall", "mean"),
                                   fidelity_precision=("precision", "mean"), faithfulness=("faithfulness", "mean"),
                                   causal_rate=("causal_language", "mean"), mean_latency_s=("latency_s", "mean"),
                                   mean_tokens_in=("tokens_in", "mean"),
                                   mean_tokens_out=("tokens_out", "mean")).round(3).reset_index()
    cases = df.drop_duplicates("case")[["driver", "race", "probability", "label", "actual_finish"]]
    md = ["# Prediction explanation cases", "", md_table(cases), "", md_table(summ) if len(summ) else
          "(no successful model calls - check the API key)"]
    (OUT / "explanations_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


def rescore() -> None:
    """Re-grade the saved explanation texts with the current eval/metrics.py: the predictions and their contexts
    are rebuilt locally (saved M1 model + graph facts), no model is called. Latency and tokens are kept."""
    df = pd.read_csv(OUT / "explanations.csv")
    preds = dict(predictions())
    nan = float("nan")
    out = {"top_k_recall": [], "precision": [], "named": [], "top": [], "causal_language": [], "faithfulness": []}
    for r in df.itertuples():
        p = preds[r.case]
        text = "" if pd.isna(r.explanation) else str(r.explanation)
        fid = fidelity(text, p.top_up, p.top_down)
        out["top_k_recall"].append(fid["top_k_recall"])
        out["precision"].append(fid["precision"])
        out["named"].append(fid["named"])
        out["top"].append(fid["top"])
        out["causal_language"].append(causal(text))
        out["faithfulness"].append(nan if r.api_error else faithful(text, explain_context(p)))
    for k, v in out.items():
        df[k] = v
    summarise(df)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--sleep", type=float, default=1.0)
    ap.add_argument("--rescore", action="store_true", help="re-grade the saved explanations only (no API calls)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.rescore:
        return rescore()
    rows = []
    for q, p in predictions():
        ctx = explain_context(p)
        for model in args.models or llm_models():
            a = explain(p, model)
            fid = fidelity(a.text, p.top_up, p.top_down)
            rows.append({"case": q, "driver": p.driver, "race": p.race, "probability": p.probability,
                         "label": p.label, "actual_finish": p.actual_finish, "model": model,
                         "api_error": a.api_error, "explanation": a.text,
                         "top_k_recall": fid["top_k_recall"], "precision": fid["precision"],
                         "named": fid["named"], "top": fid["top"], "causal_language": causal(a.text),
                         "faithfulness": faithful(a.text, ctx), "latency_s": a.latency_s,
                         "tokens_in": a.tokens_in, "tokens_out": a.tokens_out})
            print(f"{model:35s} {p.driver} @ {p.race}: {p.probability:.3f} {p.label} api_error={a.api_error}")
            time.sleep(args.sleep)
    summarise(pd.DataFrame(rows))


if __name__ == "__main__":
    main()
