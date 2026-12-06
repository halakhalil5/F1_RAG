"""
Unit tests for the answer check (f1rag/answer_check.py) and the retry / fallback flow in f1rag/answer.py.
No knowledge graph and no API key needed (rows are built by hand, the model is faked).

    python -m eval.test_answer_check        # plain asserts
    python -m pytest eval/test_answer_check.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from contracts import Entities, Retrieval
from f1rag import answer as A
from f1rag.answer_check import check_answer
from f1rag.llm import LLMReply


def ret(rows: list[dict], template_id: str = "none") -> Retrieval:
    return Retrieval(template_id=template_id, cypher="", params={}, columns=list(rows[0]) if rows else [],
                     rows=rows)


LECLERC = Entities(values={"driver": 844, "season": 2022, "metric": "podiums"},
                   names={"driver": "Charles Leclerc", "season": "2022"})
LECLERC_ROWS = ret([{"Driver": "Charles Leclerc", "Starts": 22, "Points": 308.0, "Wins": 3, "Podiums": 11,
                     "Avg_Finish": 4.6842}])
Q_LECLERC = "How many podiums did Leclerc get in 2022?"

PODIUM = ret([{"Race": "2021 Abu Dhabi Grand Prix", "Position": 1, "Driver": "Max Verstappen", "Constructor": "Red Bull"},
              {"Race": "2021 Abu Dhabi Grand Prix", "Position": 2, "Driver": "Lewis Hamilton", "Constructor": "Mercedes"}])
PODIUM_ENTS = Entities(values={"race": 1073}, names={"race": "2021 Abu Dhabi Grand Prix"})


def check(text, r=LECLERC_ROWS, e=LECLERC, q=Q_LECLERC):
    return check_answer(text, r, e, q)


# --------------------------------------------------------------------------- numbers
def test_exact_number_passes():
    assert check("Charles Leclerc got 11 podiums in 2022.").passed


def test_rounded_decimal_passes():
    assert check("His average finish was 4.68.").passed
    assert check("His average finish was 4.7.").passed


def test_rate_as_percentage_passes():
    r = ret([{"Constructor": "Williams", "Reliability": 0.931, "Entries": 300}])
    e = Entities(values={"constructor": 3}, names={"constructor": "Williams"})
    for text in ("Williams were classified 93.1% of the time.", "Williams were classified 93% of the time.",
                 "Williams had a reliability of 0.93."):
        assert check(text, r, e, "How reliable was Williams?").passed, text


def test_year_from_question_passes():
    r = ret([{"Driver": "Lewis Hamilton", "Wins": 8}])
    e = Entities(values={"driver": 1, "circuit": 9, "year_to": 2019}, names={"driver": "Lewis Hamilton"})
    assert check("Lewis Hamilton won 8 times at Silverstone before 2020.", r, e,
                 "How many wins did Hamilton have at Silverstone before 2020?").passed


def test_ordinal_1st_passes():
    assert check("Max Verstappen finished 1st and Lewis Hamilton 2nd.", PODIUM, PODIUM_ENTS,
                 "Who was on the podium?").passed


def test_invented_number_fails():
    c = check("Charles Leclerc got 14 podiums in 2022.")
    assert not c.passed and c.extra_numbers == ["14"], c


def test_invented_percentage_fails():
    c = check("Leclerc got 11 podiums, 14% more than before.")
    assert not c.passed and c.extra_numbers == ["14%"], c


def test_entity_ids_are_not_allowed():
    c = check("Driver 844 got 11 podiums.")
    assert not c.passed and "844" in c.extra_numbers, c


def test_numbers_in_entity_names_and_string_cells_pass():
    r = ret([{"Driver": "Valtteri Bottas", "Status": "+1 Lap", "Classified_Position": 6}])
    e = Entities(values={"race": 1073, "driver": 822}, names={"race": "2021 Abu Dhabi Grand Prix",
                                                              "driver": "Valtteri Bottas"})
    assert check("At the 2021 Abu Dhabi Grand Prix Valtteri Bottas was 6th, +1 Lap down.", r, e,
                 "How did Bottas finish in Abu Dhabi?").passed


def test_scope_range_and_data_years_pass():
    assert check("Leclerc got 11 podiums in 2022 (data covers 1950-2024).").passed


def test_number_words():
    assert check("Leclerc won three races and took eleven podiums.").passed
    c = check("Leclerc took twelve podiums.")
    assert not c.passed and c.extra_numbers == ["twelve"], c


# --------------------------------------------------------------------------- F1 tokens
def test_reached_q3_passes():
    r = ret([{"Driver": "Lando Norris", "Poles": 1, "Q3_Appearances": 20}])
    e = Entities(values={"driver": 846, "season": 2024}, names={"driver": "Lando Norris", "season": "2024"})
    assert check("Lando Norris reached Q3 20 times in 2024.", r, e, "How often did Norris reach Q3 in 2024?").passed


def test_formula_1_passes():
    assert check("In Formula 1 terms, Leclerc got 11 podiums in 2022 - an F1 career high for the data.").passed


def test_finished_p2_passes_and_p7_fails():
    assert check("Lewis Hamilton finished P2.", PODIUM, PODIUM_ENTS, "Who was second?").passed
    c = check("Lewis Hamilton finished P7.", PODIUM, PODIUM_ENTS, "Who was second?")
    assert not c.passed and c.extra_numbers == ["P7"], c


# --------------------------------------------------------------------------- names
def test_invented_driver_name_fails():
    c = check("Charles Leclerc got 11 podiums, two more than Max Verstappen.")
    assert not c.passed and "Max Verstappen" in c.extra_names, c


def test_invented_constructor_fails():
    c = check("Charles Leclerc got 11 podiums, more than anyone at Mercedes.")
    assert not c.passed and c.extra_names == ["Mercedes"], c


def test_name_in_rows_passes():
    assert check("Verstappen won ahead of Hamilton, with Red Bull beating Mercedes.", PODIUM, PODIUM_ENTS,
                 "Who was on the podium?").passed


def test_common_words_are_not_names():
    assert check("The driver finished second.").passed
    assert check("Leclerc got 11 podiums in 2022; may the data speak for itself, a hill to climb.").passed


# --------------------------------------------------------------------------- the percentage rule is for rates only
WILLIAMS = ret([{"Constructor": "Williams", "Races": 21, "Points": 1, "Wins": 0, "Podiums": 0, "Reliability": 0.905}])
WILLIAMS_ENTS = Entities(values={"constructor": 3, "season": 2019}, names={"constructor": "Williams", "season": "2019"})
Q_WILLIAMS = "How did Williams do in 2019?"


def test_count_of_one_does_not_allow_100():
    c = check("Williams scored 100 points in 2019.", WILLIAMS, WILLIAMS_ENTS, Q_WILLIAMS)
    assert not c.passed and c.extra_numbers == ["100"], c


def test_rate_as_percentage_still_passes():
    for text in ("Williams had a reliability of 90.5% in 2019.", "Williams had a reliability of 0.905 in 2019."):
        assert check(text, WILLIAMS, WILLIAMS_ENTS, Q_WILLIAMS).passed, text


def test_full_reliability_as_100_percent_passes():
    r = ret([{"Constructor": "Mercedes", "Points": 500, "Reliability": 1.0}])
    e = Entities(values={"constructor": 131, "season": 2019}, names={"constructor": "Mercedes", "season": "2019"})
    assert check("Mercedes had 100% reliability in 2019.", r, e, "How reliable was Mercedes in 2019?").passed


def test_one_win_passes_100_wins_flagged():
    r = ret([{"Driver": "Charles Leclerc", "Wins": 1, "Podiums": 5}])
    e = Entities(values={"driver": 844, "season": 2019}, names={"driver": "Charles Leclerc", "season": "2019"})
    q = "How many wins did Leclerc get in 2019?"
    assert check("Charles Leclerc got 1 win in 2019.", r, e, q).passed
    c = check("Charles Leclerc got 100 wins in 2019.", r, e, q)
    assert not c.passed and c.extra_numbers == ["100"], c


def test_metric_faithfulness_same_rule():
    from eval.metrics import faithful
    ctx = A.build_context(Q_WILLIAMS, "constructor_performance", WILLIAMS_ENTS, WILLIAMS)
    assert faithful("Williams scored 100 points in 2019.", ctx) == 0.0
    assert faithful("Williams had a reliability of 90.5% in 2019.", ctx) == 1.0
    assert faithful("Williams had a reliability of 0.905 in 2019.", ctx) == 1.0


# --------------------------------------------------------------------------- retry / fallback flow in answer()
class FakeModel:
    def __init__(self, *replies):
        self.replies, self.prompts = list(replies), []

    def __call__(self, model, system, user, **kw):
        self.prompts.append(user)
        return LLMReply(text=self.replies.pop(0), latency_s=1.0, tokens_in=100, tokens_out=20)


def run_answer(fake, check=True):
    old_chat, old_key = A.chat, A.has_key
    A.chat, A.has_key = fake, (lambda m: True)
    try:
        return A.answer(Q_LECLERC, "driver_performance", LECLERC, LECLERC_ROWS, "fake:model", answer_check=check)
    finally:
        A.chat, A.has_key = old_chat, old_key


def test_check_off_changes_nothing():
    a = run_answer(FakeModel("Leclerc got 14 podiums."), check=False)
    assert a.text == "Leclerc got 14 podiums." and a.check_action == "none" and a.check_passed is None
    assert (a.latency_total_s, a.tokens_in_total) == (a.latency_s, a.tokens_in)


def test_check_passed():
    a = run_answer(FakeModel("Charles Leclerc got 11 podiums in 2022."))
    assert a.check_action == "passed" and a.check_passed and a.tokens_in_total == 100


def test_check_retried():
    fake = FakeModel("Leclerc got 14 podiums.", "Leclerc got 11 podiums in 2022.")
    a = run_answer(fake)
    assert a.check_action == "retried" and a.check_passed and a.check_flags == ["14"]
    assert a.text == "Leclerc got 11 podiums in 2022."
    assert "These values are not in the results, remove them: 14" in fake.prompts[1]
    assert fake.prompts[1].endswith("Answer:")
    assert (a.latency_s, a.latency_total_s, a.tokens_in_total, a.tokens_out_total) == (1.0, 2.0, 200, 40)


def test_check_fallback():
    a = run_answer(FakeModel("Leclerc got 14 podiums.", "Leclerc got 14 podiums, honestly."))
    assert a.check_action == "fallback" and a.check_passed is False and a.text == a.fallback_text
    assert a.check_flags == ["14"] and a.tokens_in_total == 200


def test_api_failure_keeps_old_behaviour():
    def broken(*a, **k):
        raise A.LLMError("down")
    a = run_answer(broken)
    assert a.api_error and a.text == a.fallback_text and a.check_action == "none"


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {name}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
