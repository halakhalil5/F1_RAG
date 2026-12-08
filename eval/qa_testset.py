"""
Question-answering test set (Section 6): 40 items across all question types, including ambiguous names,
follow-ups, a missing slot, out-of-scope questions and empty results.

Gold facts are NOT hand-written numbers: they are the rows returned by the correct template (chosen from the
gold intent + gold entities below) at evaluation time.  Each item:
  turns           messages sent in order in one session (the last one is scored)
  intent          gold intent of the last turn
  entities        gold entities by NAME (resolved to ids by eval/gold.py); "metric" picks the template
  expect_status   answered | clarify | no_data | out_of_scope
  kind            normal | followup | ambiguous | missing_slot | empty | out_of_scope
"""

QA_TESTSET = [
    # ---------------- driver_stats
    {"id": "q01", "turns": ["How many podiums did Leclerc get in 2022?"], "intent": "driver_stats",
     "entities": {"driver": "Charles Leclerc", "season": 2022, "metric": "podiums"}, "expect_status": "answered", "kind": "normal"},
    {"id": "q02", "turns": ["How many podiums did Leclerc get in 2022?", "And in 2020?"], "intent": "driver_stats",
     "entities": {"driver": "Charles Leclerc", "season": 2020, "metric": "podiums"}, "expect_status": "answered", "kind": "followup"},
    {"id": "q03", "turns": ["How many podiums did Leclerc get in 2022?", "What about Norris?"], "intent": "driver_stats",
     "entities": {"driver": "Lando Norris", "season": 2022, "metric": "podiums"}, "expect_status": "answered", "kind": "followup"},
    {"id": "q04", "turns": ["How many career wins does Sebastian Vettel have?"], "intent": "driver_stats",
     "entities": {"driver": "Sebastian Vettel", "metric": "wins"}, "expect_status": "answered", "kind": "normal"},
    {"id": "q05", "turns": ["What is Hamilton's average finishing position at Monaco?"], "intent": "driver_stats",
     "entities": {"driver": "Lewis Hamilton", "circuit": "monaco", "metric": "avg_finish"}, "expect_status": "answered", "kind": "normal"},
    {"id": "q06", "turns": ["How many points did Alonso score between 2005 and 2006?", "How many points did he score in 2012?"],
     "intent": "driver_stats", "entities": {"driver": "Fernando Alonso", "season": 2012, "metric": "points"},
     "expect_status": "answered", "kind": "followup"},
    {"id": "q07", "turns": ["How many points did Schumacher score?"], "intent": "driver_stats",
     "entities": {"metric": "points"}, "expect_status": "clarify", "kind": "ambiguous"},
    {"id": "q08", "turns": ["How many points did Schumacher score?", "Michael"], "intent": "driver_stats",
     "entities": {"driver": "Michael Schumacher", "metric": "points"}, "expect_status": "answered", "kind": "ambiguous"},
    # ---------------- head_to_head
    {"id": "q09", "turns": ["Who finished ahead more often, Norris or Ricciardo at McLaren?"], "intent": "head_to_head",
     "entities": {"driver": "Lando Norris", "driver_b": "Daniel Ricciardo", "constructor": "McLaren",
                  "metric": "finished_ahead"}, "expect_status": "answered", "kind": "normal"},
    {"id": "q10", "turns": ["Who out-qualified who more often, Leclerc or Sainz?"], "intent": "head_to_head",
     "entities": {"driver": "Charles Leclerc", "driver_b": "Carlos Sainz", "metric": "qualified_ahead"},
     "expect_status": "answered", "kind": "normal"},
    {"id": "q11", "turns": ["How did Verstappen compare with Perez in 2022?"], "intent": "head_to_head",
     "entities": {"driver": "Max Verstappen", "driver_b": "Sergio Perez", "season": 2022, "metric": "finished_ahead"},
     "expect_status": "answered", "kind": "normal"},
    # ---------------- constructor_performance
    {"id": "q12", "turns": ["How many points did Ferrari score in 2019?"], "intent": "constructor_performance",
     "entities": {"constructor": "Ferrari", "season": 2019, "metric": "points"}, "expect_status": "answered", "kind": "normal"},
    {"id": "q13", "turns": ["How reliable was Williams between 2014 and 2021?"], "intent": "constructor_performance",
     "entities": {"constructor": "Williams", "year_from": 2014, "year_to": 2021, "metric": "reliability"},
     "expect_status": "answered", "kind": "normal"},
    {"id": "q14", "turns": ["Which drivers raced for Red Bull in 2019?"], "intent": "constructor_performance",
     "entities": {"constructor": "Red Bull", "season": 2019, "metric": "drivers"}, "expect_status": "answered", "kind": "normal"},
    # ---------------- race_result
    {"id": "q15", "turns": ["Who won the 2019 German Grand Prix?"], "intent": "race_result",
     "entities": {"race": "2019 German Grand Prix", "season": 2019, "metric": "winner"}, "expect_status": "answered", "kind": "normal"},
    {"id": "q16", "turns": ["Who was on the podium at the 2021 Abu Dhabi Grand Prix?"], "intent": "race_result",
     "entities": {"race": "2021 Abu Dhabi Grand Prix", "season": 2021, "metric": "podium"}, "expect_status": "answered", "kind": "normal"},
    {"id": "q17", "turns": ["Where did Hamilton finish at the 2020 Turkish Grand Prix?"], "intent": "race_result",
     "entities": {"race": "2020 Turkish Grand Prix", "driver": "Lewis Hamilton", "season": 2020, "metric": "driver_finish"},
     "expect_status": "answered", "kind": "normal"},
    {"id": "q18", "turns": ["How many cars retired from the 2016 Monaco Grand Prix?"], "intent": "race_result",
     "entities": {"race": "2016 Monaco Grand Prix", "season": 2016, "metric": "retirements"}, "expect_status": "answered", "kind": "normal"},
    {"id": "q19", "turns": ["Who won the 2019 German Grand Prix?", "And in 2018?"], "intent": "race_result",
     "entities": {"race": "2018 German Grand Prix", "season": 2018, "metric": "winner"}, "expect_status": "answered", "kind": "followup"},
    {"id": "q20", "turns": ["Who won the German Grand Prix?", "2019"], "intent": "race_result",
     "entities": {"race": "2019 German Grand Prix", "season": 2019, "metric": "winner"}, "expect_status": "answered", "kind": "missing_slot"},
    # ---------------- circuit_facts
    {"id": "q21", "turns": ["Where is the Suzuka circuit?"], "intent": "circuit_facts",
     "entities": {"circuit": "suzuka", "metric": "location"}, "expect_status": "answered", "kind": "normal"},
    {"id": "q22", "turns": ["How many Grands Prix have been held at Monza?"], "intent": "circuit_facts",
     "entities": {"circuit": "monza", "metric": "races_held"}, "expect_status": "answered", "kind": "normal"},
    {"id": "q23", "turns": ["Who has won the most races at Interlagos?"], "intent": "circuit_facts",
     "entities": {"circuit": "interlagos", "metric": "top_winners"}, "expect_status": "answered", "kind": "normal"},
    # ---------------- qualifying_grid
    {"id": "q24", "turns": ["Who took pole at the 2023 Monaco Grand Prix?"], "intent": "qualifying_grid",
     "entities": {"race": "2023 Monaco Grand Prix", "season": 2023, "metric": "pole"}, "expect_status": "answered", "kind": "normal"},
    {"id": "q25", "turns": ["How many pole positions did Hamilton get in 2015?"], "intent": "qualifying_grid",
     "entities": {"driver": "Lewis Hamilton", "season": 2015, "metric": "poles_count"}, "expect_status": "answered", "kind": "normal"},
    {"id": "q26", "turns": ["Which driver gained the most places from the grid at Monza in 2021?"], "intent": "qualifying_grid",
     "entities": {"race": "2021 Italian Grand Prix", "season": 2021, "metric": "grid_gain"}, "expect_status": "answered", "kind": "normal"},
    # ---------------- pit_stops
    {"id": "q27", "turns": ["What was the fastest pit stop at the 2023 Qatar Grand Prix?"], "intent": "pit_stops",
     "entities": {"race": "2023 Qatar Grand Prix", "season": 2023, "metric": "fastest"}, "expect_status": "answered", "kind": "normal"},
    {"id": "q28", "turns": ["How many pit stops did Verstappen make at the 2022 Hungarian Grand Prix?"], "intent": "pit_stops",
     "entities": {"race": "2022 Hungarian Grand Prix", "driver": "Max Verstappen", "season": 2022, "metric": "stops_per_driver"},
     "expect_status": "answered", "kind": "normal"},
    {"id": "q29", "turns": ["Which team had the quickest average pit stop at the 2019 Monaco Grand Prix?"], "intent": "pit_stops",
     "entities": {"race": "2019 Monaco Grand Prix", "season": 2019, "metric": "team_avg_duration"},
     "expect_status": "answered", "kind": "normal"},
    # ---------------- season_history
    {"id": "q30", "turns": ["Who scored the most Grand Prix points in 2016?"], "intent": "season_history",
     "entities": {"season": 2016, "metric": "points_leader"}, "expect_status": "answered", "kind": "normal"},
    {"id": "q31", "turns": ["Which drivers changed teams between 2020 and 2021?"], "intent": "season_history",
     "entities": {"year_from": 2020, "year_to": 2021, "metric": "team_changes"}, "expect_status": "answered", "kind": "normal"},
    {"id": "q32", "turns": ["How many races were held in the 2024 season?"], "intent": "season_history",
     "entities": {"season": 2024, "metric": "race_count"}, "expect_status": "answered", "kind": "normal"},
    # ---------------- empty results
    {"id": "q33", "turns": ["What was the fastest pit stop at the 2005 Monaco Grand Prix?"], "intent": "pit_stops",
     "entities": {"race": "2005 Monaco Grand Prix", "season": 2005, "metric": "fastest"}, "expect_status": "no_data", "kind": "empty"},
    {"id": "q34", "turns": ["How many pole positions did Fangio get in 1955?"], "intent": "qualifying_grid",
     "entities": {"driver": "Juan Fangio", "season": 1955, "metric": "poles_count"}, "expect_status": "no_data", "kind": "empty"},
    # ---------------- out of scope
    {"id": "q35", "turns": ["What is the capital of France?"], "intent": "out_of_scope", "entities": {},
     "expect_status": "out_of_scope", "kind": "out_of_scope"},
    {"id": "q36", "turns": ["Who holds the lap record at Silverstone?"], "intent": "out_of_scope", "entities": {},
     "expect_status": "out_of_scope", "kind": "out_of_scope"},
    # ---------------- fastest laps (Result.rank / fastestLapTime, data from 2004)
    {"id": "q37", "turns": ["What was Hamilton's fastest lap time in Monaco 2019?"], "intent": "race_result",
     "entities": {"driver": "Lewis Hamilton", "race": "2019 Monaco Grand Prix", "season": 2019, "metric": "fastest_lap"},
     "expect_status": "answered", "kind": "normal"},
    {"id": "q38", "turns": ["Who set the fastest lap at the 2021 Abu Dhabi Grand Prix?"], "intent": "race_result",
     "entities": {"race": "2021 Abu Dhabi Grand Prix", "season": 2021, "metric": "fastest_lap"},
     "expect_status": "answered", "kind": "normal"},
    {"id": "q39", "turns": ["How many fastest laps did Bottas set in 2019?"], "intent": "driver_stats",
     "entities": {"driver": "Valtteri Bottas", "season": 2019, "metric": "fastest_laps"},
     "expect_status": "answered", "kind": "normal"},
    {"id": "q40", "turns": ["Who set the fastest lap at the 1998 Monaco Grand Prix?"], "intent": "race_result",
     "entities": {"race": "1998 Monaco Grand Prix", "season": 1998, "metric": "fastest_lap"},
     "expect_status": "no_data", "kind": "empty"},
]
