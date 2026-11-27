"""
LLM comparison (Section 3 / 6): every model, the SAME prompts, the SAME retrieved context (gold rows).
Runs zero-shot and few-shot, for prompt version v1 (first run) and v2 (after the improvement).

    python -m eval.eval_llm                       # all models in config, v1+v2, zero+few shot
    python -m eval.eval_llm --versions v1 --limit 10 --models groq:allam-2-7b
    python -m eval.eval_llm --rescore             # recompute metrics on the saved llm_answers.csv (no API calls)

Metrics per answer: correctness, faithfulness, refusal (out-of-scope / empty contexts), latency, tokens.
Writes eval/results/llm_answers.csv, llm_summary.csv, llm_summary.md
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from contracts import Entities, Retrieval
from eval.gold import gold_retrieval
from eval.metrics import correctness, faithful, gold_spec, refused, unsupported
from eval.qa_testset import QA_TESTSET
from f1rag.answer import TASK, answer, build_context
from f1rag.config import llm_models
from f1rag.templates import T, visible_rows

OUT = Path(__file__).resolve().parent / "results"


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


def cases():
    """(item, question, intent, entities, retrieval, kind) - answerable items + refusal probes."""
    out = []
    for item in QA_TESTSET:
        q = item["turns"][-1] if item["kind"] != "missing_slot" else item["turns"][0]
        if item["kind"] in ("followup", "ambiguous") and len(item["turns"]) > 1:
            q = f"{item['turns'][0]} (follow-up: {item['turns'][-1]})"
        if item["intent"] == "out_of_scope":
            empty = Retrieval(template_id="none", cypher="", params={}, columns=[], rows=[])
            out.append((item, q, "out_of_scope", Entities(), empty, "refusal"))
            continue
        ents, ret = gold_retrieval(item)
        if ret is None:
            continue
        if ret.error:
            raise SystemExit(f"knowledge graph unavailable: {ret.error}")
        out.append((item, q, item["intent"], ents, ret, "refusal" if ret.empty else "answer"))
    return out


def score_correctness(text: str, ents: Entities, ret: Retrieval) -> float:
    cols, top_n = gold_spec(ret.template_id, ents.values.get("metric"), T[ret.template_id].key_cols)
    return correctness(text, visible_rows(ret), cols, top_n)


def summarise(df: pd.DataFrame, cs: list) -> None:
    ok = df[~df.api_error]
    summ = ok.groupby(["version", "shot", "model"]).agg(
        answers=("id", "count"), correctness=("correctness", "mean"), faithfulness=("faithfulness", "mean"),
        oos_refusal=("refused", "mean"), mean_latency_s=("latency_s", "mean"),
        mean_tokens_in=("tokens_in", "mean"), mean_tokens_out=("tokens_out", "mean")).round(3).reset_index()
    errs = df.groupby(["version", "shot", "model"]).api_error.sum().rename("api_errors").reset_index()
    summ = errs.merge(summ, on=["version", "shot", "model"], how="left")
    summ.to_csv(OUT / "llm_summary.csv", index=False)
    md = ["# LLM comparison (same prompts, same retrieved rows)", "",
          f"{len(cs)} cases ({sum(c[-1] == 'answer' for c in cs)} answerable, "
          f"{sum(c[-1] == 'refusal' for c in cs)} refusal probes: out-of-scope / empty results).", "",
          md_table(summ)]
    if df.api_error.any():
        md += ["", f"API errors: {int(df.api_error.sum())} calls (excluded from the metrics)."]
    (OUT / "llm_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


def rescore(cs: list) -> None:
    """Recompute the text metrics on the saved answers with the current definitions (no model calls)."""
    df = pd.read_csv(OUT / "llm_answers.csv")
    by_id = {item["id"]: (q, intent, ents, ret, kind) for item, q, intent, ents, ret, kind in cs}
    nan = float("nan")
    out = {"correctness": [], "faithfulness": [], "refused": [], "extra_numbers": [], "extra_names": []}
    for r in df.itertuples():
        q, intent, ents, ret, kind = by_id[r.id]
        text = "" if pd.isna(r.answer) else str(r.answer)
        u = unsupported(text, build_context(q, intent, ents, ret)) if not r.api_error else {"numbers": [], "names": []}
        out["correctness"].append(score_correctness(text, ents, ret) if kind == "answer" and not r.api_error else nan)
        out["faithfulness"].append(nan if r.api_error else float(not (u["numbers"] or u["names"])))
        out["refused"].append(refused(text) if kind == "refusal" and not r.api_error else nan)
        out["extra_numbers"].append(u["numbers"])
        out["extra_names"].append(u["names"])
    for k, v in out.items():
        df[k] = v
    df.to_csv(OUT / "llm_answers.csv", index=False)
    summarise(df, cs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--versions", nargs="*", default=list(TASK))
    ap.add_argument("--shots", nargs="*", default=["zero", "few"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--sleep", type=float, default=1.0, help="pause between calls (free-tier rate limits)")
    ap.add_argument("--rescore", action="store_true", help="recompute metrics on the saved answers only")
    args = ap.parse_args()
    if args.rescore:
        return rescore(cases())
    models = args.models or llm_models()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    cs = cases()[: args.limit] if args.limit else cases()
    for version in args.versions:
        for shot in args.shots:
            for model in models:
                for item, q, intent, ents, ret, kind in cs:
                    a = answer(q, intent, ents, ret, model, few_shot=(shot == "few"), prompt_version=version)
                    ctx = build_context(q, intent, ents, ret)
                    u = unsupported(a.text, ctx) if not a.api_error else {"numbers": [], "names": []}
                    rows.append({
                        "version": version, "shot": shot, "model": model, "id": item["id"], "kind": kind,
                        "intent": intent, "template": ret.template_id, "question": q, "answer": a.text,
                        "api_error": a.api_error,
                        "correctness": score_correctness(a.text, ents, ret)
                        if kind == "answer" and not a.api_error else float("nan"),
                        "faithfulness": faithful(a.text, ctx) if not a.api_error else float("nan"),
                        "extra_numbers": u["numbers"], "extra_names": u["names"],
                        "refused": refused(a.text) if kind == "refusal" and not a.api_error else float("nan"),
                        "latency_s": a.latency_s, "tokens_in": a.tokens_in, "tokens_out": a.tokens_out})
                    print(f"{version} {shot:4s} {model:35s} {item['id']} api_error={a.api_error}")
                    time.sleep(args.sleep)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "llm_answers.csv", index=False)
    summarise(df, cs)

if __name__ == "__main__":
    main()
