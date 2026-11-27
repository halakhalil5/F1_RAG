"""
QA pipeline evaluation + error analysis by stage (Section 6).
Runs every test item through the real Session (no language model: retrieval only) and compares with gold.

    python -m eval.eval_qa
Writes eval/results/qa_pipeline.csv and qa_error_analysis.md
Stages: intent -> entity -> query (template / rows) -> status (clarify / refusal / no-data handling)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from eval.gold import gold_retrieval
from eval.qa_testset import QA_TESTSET
from f1rag.pipeline import Session
from f1rag.templates import visible_rows

OUT = Path(__file__).resolve().parent / "results"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    recs = []
    for item in QA_TESTSET:
        s = Session()
        turn = None
        for msg in item["turns"]:
            turn = s.process(msg, models=[])
        g_ents, g_ret = gold_retrieval(item)
        pred_intent = turn.intent.intent
        got_vals = {k: v for k, v in (turn.entities.values if turn.entities else {}).items()
                    if k not in ("gp", "features", "circuit") or k in item["entities"]}
        gold_vals = g_ents.values if g_ents else {}
        ent_ok = all(got_vals.get(k) == v for k, v in gold_vals.items())
        tmpl_ok = rows_ok = None
        if g_ret is not None and turn.retrieval is not None:
            tmpl_ok = turn.retrieval.template_id == g_ret.template_id
            rows_ok = visible_rows(turn.retrieval) == visible_rows(g_ret)
        status_ok = turn.status == item["expect_status"]
        if pred_intent != item["intent"]:
            stage = "intent"
        elif item["expect_status"] in ("answered", "no_data") and not ent_ok:
            stage = "entity"
        elif tmpl_ok is False or rows_ok is False:
            stage = "query"
        elif not status_ok:
            stage = "status/graph" if turn.status == "graph_error" else "status"
        else:
            stage = "ok"
        recs.append({"id": item["id"], "kind": item["kind"], "turns": " | ".join(item["turns"]),
                     "gold_intent": item["intent"], "pred_intent": pred_intent,
                     "gold_entities": gold_vals, "pred_entities": got_vals, "entities_ok": ent_ok,
                     "gold_template": g_ret.template_id if g_ret else None,
                     "pred_template": turn.retrieval.template_id if turn.retrieval else None,
                     "rows_ok": rows_ok, "expect_status": item["expect_status"], "status": turn.status,
                     "gold_rows": len(g_ret.rows) if g_ret else None, "stage": stage,
                     "reply": turn.clarifying_question or turn.note or ""})
    df = pd.DataFrame(recs)
    df.to_csv(OUT / "qa_pipeline.csv", index=False)
    lines = ["# QA pipeline evaluation and error analysis", "",
             f"Items: {len(df)}  |  fully correct: {(df.stage == 'ok').sum()} ({(df.stage == 'ok').mean():.1%})", "",
             "| Stage of first failure | Count |", "|---|---|"]
    for stage, n in df.stage.value_counts().items():
        lines.append(f"| {stage} | {n} |")
    lines += ["", "| Kind | Items | Correct |", "|---|---|---|"]
    for kind, grp in df.groupby("kind"):
        lines.append(f"| {kind} | {len(grp)} | {(grp.stage == 'ok').sum()} |")
    lines += ["", "## Failures", ""]
    for r in df[df.stage != "ok"].itertuples():
        lines.append(f"- **{r.id}** ({r.stage}) `{r.turns}` -> intent {r.pred_intent}, status {r.status}, "
                     f"entities {r.pred_entities} (gold {r.gold_entities}), template {r.pred_template} "
                     f"(gold {r.gold_template})")
    (OUT / "qa_error_analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
