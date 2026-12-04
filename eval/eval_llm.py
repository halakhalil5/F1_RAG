"""
LLM comparison (Section 3 / 6): every model, the SAME prompts, the SAME retrieved context (gold rows).
Runs zero-shot and few-shot, for prompt version v1 (first run) and v2 (after the improvement).

    python -m eval.eval_llm                       # all models in config, v1+v2, zero+few shot
    python -m eval.eval_llm --versions v1 --limit 10 --models groq:allam-2-7b
    python -m eval.eval_llm --rescore             # recompute metrics on the saved llm_answers.csv (no API calls)
    python -m eval.eval_llm --check both          # add the answer-check dimension (off / on) to a normal run
    python -m eval.eval_llm --check-eval          # answer check: (v1|v2) x (off|on), zero-shot, all models,
                                                  # + (v1, few-shot, off|on) for allam; reuses llm_answers.csv

Metrics per answer: correctness, faithfulness, refusal (out-of-scope / empty contexts), latency, tokens.
Writes eval/results/llm_answers.csv, llm_summary.csv, llm_summary.md
--check-eval writes eval/results/llm_answers_check.csv and llm_summary_check.md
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
from f1rag.llm import LLMReply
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
    keys = ["version", "shot", "model"] + (["check"] if "check" in df and df.check.nunique() > 1 else [])
    summ = ok.groupby(keys).agg(
        answers=("id", "count"), correctness=("correctness", "mean"), faithfulness=("faithfulness", "mean"),
        oos_refusal=("refused", "mean"), mean_latency_s=("latency_s", "mean"),
        mean_tokens_in=("tokens_in", "mean"), mean_tokens_out=("tokens_out", "mean")).round(3).reset_index()
    errs = df.groupby(keys).api_error.sum().rename("api_errors").reset_index()
    summ = errs.merge(summ, on=keys, how="left")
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


def answer_row(a, item, q, intent, ents, ret, kind) -> dict:
    """Metrics for one answer. Faithfulness is always eval/metrics.py, never the answer checker."""
    ctx = build_context(q, intent, ents, ret)
    u = unsupported(a.text, ctx) if not a.api_error else {"numbers": [], "names": []}
    return {"id": item["id"], "kind": kind, "intent": intent, "template": ret.template_id, "question": q,
            "answer": a.text, "api_error": a.api_error,
            "correctness": score_correctness(a.text, ents, ret) if kind == "answer" and not a.api_error
            else float("nan"),
            "faithfulness": faithful(a.text, ctx) if not a.api_error else float("nan"),
            "extra_numbers": u["numbers"], "extra_names": u["names"],
            "refused": refused(a.text) if kind == "refusal" and not a.api_error else float("nan"),
            "latency_s": a.latency_s, "tokens_in": a.tokens_in, "tokens_out": a.tokens_out}


def check_cols(a) -> dict:
    return {"check_action": a.check_action, "check_passed": a.check_passed, "check_flags": a.check_flags,
            "latency_total_s": a.latency_total_s, "tokens_in_total": a.tokens_in_total,
            "tokens_out_total": a.tokens_out_total}


# --------------------------------------------------------------------------- answer check (post-generation)
CHECK_CONFIGS = [("v1", "zero", False), ("v1", "zero", True), ("v2", "zero", False), ("v2", "zero", True)]
EXTRA_CHECK_CONFIGS = {"groq:allam-2-7b": [("v1", "few", False), ("v1", "few", True)]}   # can the check rescue few-shot?


def _saved_replies() -> dict:
    """(version, shot, model, id) -> LLMReply from llm_answers.csv (answers without an API error only)."""
    path = OUT / "llm_answers.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    return {(r.version, r.shot, r.model, r.id): LLMReply(text="" if pd.isna(r.answer) else str(r.answer),
                                                         latency_s=float(r.latency_s), tokens_in=int(r.tokens_in),
                                                         tokens_out=int(r.tokens_out))
            for r in df.itertuples() if not r.api_error}


def check_eval(models: list[str], cs: list, sleep: float) -> None:
    """The check is post-processing: the saved first answers are reused and only retries (or answers missing
    from llm_answers.csv) call the API."""
    saved = _saved_replies()
    rows, calls = [], 0
    for model in models:
        for version, shot, check in CHECK_CONFIGS + EXTRA_CHECK_CONFIGS.get(model, []):
            config = f"{version} {shot}-shot check-{'on' if check else 'off'}"
            for item, q, intent, ents, ret, kind in cs:
                reuse = saved.get((version, shot, model, item["id"]))
                a = answer(q, intent, ents, ret, model, few_shot=(shot == "few"), prompt_version=version,
                           answer_check=check, reuse_reply=reuse)
                n = (reuse is None) + (a.check_action in ("retried", "fallback"))
                calls += n
                rows.append({"config": config, "version": version, "shot": shot, "check": check, "model": model,
                             "reused_first_answer": reuse is not None, "api_calls": n,
                             **answer_row(a, item, q, intent, ents, ret, kind), **check_cols(a)})
                print(f"{config:24s} {model:30s} {item['id']} action={a.check_action} calls={n}")
                if n:
                    time.sleep(sleep)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "llm_answers_check.csv", index=False)
    summarise_check(df, cs, calls)


def summarise_check(df: pd.DataFrame, cs: list, calls: int) -> None:
    ok = df[~df.api_error].copy()
    ok["retry"] = ok.check_action.isin(["retried", "fallback"])
    ok["fallback"] = ok.check_action.eq("fallback")
    order = list(dict.fromkeys(df.config))
    summ = ok.groupby(["model", "config"], sort=False).agg(
        answers=("id", "count"), correctness=("correctness", "mean"), faithfulness=("faithfulness", "mean"),
        refusal=("refused", "mean"), retry_rate=("retry", "mean"), fallback_rate=("fallback", "mean"),
        mean_latency_s_incl_retry=("latency_total_s", "mean"), mean_tokens_in=("tokens_in_total", "mean"),
        mean_tokens_out=("tokens_out_total", "mean")).round(3).reset_index()
    errs = df.groupby(["model", "config"], sort=False).api_error.sum().rename("api_errors").reset_index()
    summ = summ.merge(errs, on=["model", "config"], how="right")
    summ["_o"] = summ.config.map(order.index)
    summ = summ.sort_values(["model", "_o"], kind="stable").drop(columns="_o")
    md = ["# Answer check (post-generation): same models, same gold rows", "",
          f"{len(cs)} cases ({sum(c[-1] == 'answer' for c in cs)} answerable, "
          f"{sum(c[-1] == 'refusal' for c in cs)} refusal probes). Zero-shot unless stated.",
          "check-off rows reuse the saved answers of llm_answers.csv; check-on applies the checker to the same "
          f"first answers, so only retries called the API ({calls} calls in this run).",
          "Faithfulness is eval/metrics.py (independent of the checker); with the check on it is expected to be "
          "high by construction, so read it together with retry_rate, fallback_rate, correctness and latency.", ""]
    for model, part in summ.groupby("model", sort=False):
        md += [f"## {model}", "", md_table(part.drop(columns="model")), ""]
    if df.api_error.any():
        md += [f"API errors: {int(df.api_error.sum())} answers (excluded from the metrics)."]
    (OUT / "llm_summary_check.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--versions", nargs="*", default=list(TASK))
    ap.add_argument("--shots", nargs="*", default=["zero", "few"])
    ap.add_argument("--check", choices=["off", "on", "both"], default="off",
                    help="answer-check dimension for a normal run (default off = the original runs)")
    ap.add_argument("--check-eval", action="store_true",
                    help="run the answer-check comparison (writes llm_answers_check.csv, llm_summary_check.md)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--sleep", type=float, default=1.0, help="pause between calls (free-tier rate limits)")
    ap.add_argument("--rescore", action="store_true", help="recompute metrics on the saved answers only")
    args = ap.parse_args()
    if args.rescore:
        return rescore(cases())
    models = args.models or llm_models()
    OUT.mkdir(parents=True, exist_ok=True)
    cs = cases()[: args.limit] if args.limit else cases()
    if args.check_eval:
        return check_eval(models, cs, args.sleep)
    checks = {"off": [False], "on": [True], "both": [False, True]}[args.check]
    rows = []
    for version in args.versions:
        for shot in args.shots:
            for model in models:
                for check in checks:
                    for item, q, intent, ents, ret, kind in cs:
                        a = answer(q, intent, ents, ret, model, few_shot=(shot == "few"), prompt_version=version,
                                   answer_check=check)
                        rows.append({"version": version, "shot": shot, "model": model,
                                     **answer_row(a, item, q, intent, ents, ret, kind),
                                     **({"check": "on" if check else "off", **check_cols(a)}
                                        if args.check != "off" else {})})
                        print(f"{version} {shot:4s} {model:35s} {item['id']} api_error={a.api_error}"
                              + (f" check={a.check_action}" if check else ""))
                        time.sleep(args.sleep)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "llm_answers.csv", index=False)
    summarise(df, cs)

if __name__ == "__main__":
    main()
