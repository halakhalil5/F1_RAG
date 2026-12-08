
# Entity slot names used everywhere (Member 1 fills them, Member 2 passes them as Cypher parameters)
ENTITY_SLOTS = [
    "driver",        # driverId (int)
    "driver_b",      # second driverId, head-to-head only
    "constructor",   # constructorId (int)
    "circuit",       # circuitId (int)
    "race",          # raceId (int), resolved from Grand Prix name + year
    "season",        # year (int)
    "year_from",     # start of a range (int), inclusive
    "year_to",       # end of a range (int), inclusive
]

INTENTS = {
    # ------------------------------------------------------------------ graph intents (8)
    "driver_stats": {
        "row": "Driver performance",
        "description": "A driver's points, wins, podiums, starts, average finish or fastest laps (2004+), "
                       "optionally in one season, a year range, or at one circuit.",
        "required": ["driver"],
        "optional": ["season", "year_from", "year_to", "circuit"],
        "metrics": ["points", "wins", "podiums", "starts", "avg_finish", "fastest_laps"],
        "hops": "Result->Race (season) / Result->Race->Circuit (at a circuit)",
        "new_vs_m2": "partly (M2 Q1 and Q4 become two of its templates; podiums/starts/career are new)",
        "examples": [   # 4 DIFFERENT questions, not paraphrases
            "How many podiums did Leclerc get in 2022?",
            "How many career wins does Sebastian Vettel have?",
            "What is Hamilton's average finishing position at Monaco?",
            "How many points did Alonso score between 2005 and 2006?",
        ],
    },
    "head_to_head": {
        "row": "Head-to-head",
        "description": "Compare two drivers in races where both took part for the same team: "
                       "shared races and who finished (or qualified) ahead more often.",
        "required": ["driver", "driver_b"],
        "optional": ["constructor", "season", "year_from", "year_to"],
        "metrics": ["finished_ahead", "qualified_ahead"],
        "hops": "Result->Race<-Result plus both ->Constructor",
        "new_vs_m2": "partly (M2 Q3 generalised; qualifying head-to-head is new)",
        "examples": [
            "Who finished ahead more often, Norris or Ricciardo at McLaren?",
            "How did Verstappen compare with Perez in 2022?",
            "Who out-qualified who more often, Leclerc or Sainz?",
            "How many races did Leclerc and Vettel share as teammates at Ferrari?",
        ],
    },
    "constructor_performance": {
        "row": "Constructor performance",
        "description": "A team's points, wins, drivers used, or reliability "
                       "(share of classified finishes) in a season or over a period.",
        "required": ["constructor"],
        "optional": ["season", "year_from", "year_to"],
        "metrics": ["points", "wins", "drivers", "reliability"],
        "hops": "Result->Race, Result->Status, Result->Driver",
        "new_vs_m2": "partly (M2 Q2 reliability becomes one template; points, wins, drivers used are new)",
        "examples": [
            "How many points did Ferrari score in 2019?",
            "How reliable was Williams between 2014 and 2021?",
            "How many races did McLaren win in 1988?",
            "Which drivers raced for Red Bull in 2019?",
        ],
    },
    "race_result": {
        "row": "Race and circuit facts",
        "description": "What happened in one Grand Prix: winner, podium, a driver's finish, "
                       "how many cars retired, or the fastest lap (2004+).",
        "required": ["race"],          # from Grand Prix name + year
        "optional": ["driver"],
        "metrics": ["winner", "podium", "driver_finish", "retirements", "fastest_lap"],
        "hops": "Result->Race, Result->Driver, Result->Constructor, Result->Status",
        "new_vs_m2": "new",
        "examples": [
            "Who won the 2019 German Grand Prix?",
            "Who was on the podium at the 2021 Abu Dhabi Grand Prix?",
            "Where did Hamilton finish at the 2020 Turkish Grand Prix?",
            "How many cars retired from the 2016 Monaco Grand Prix?",
        ],
    },
    "circuit_facts": {
        "row": "Race and circuit facts",
        "description": "Facts about a circuit: location, races held there, first/last race, "
                       "and its most successful drivers.",
        "required": ["circuit"],
        "optional": ["year_from", "year_to"],
        "metrics": ["location", "races_held", "first_last", "top_winners"],
        "hops": "Race->Circuit / Result->Race->Circuit (top winners)",
        "new_vs_m2": "new (M2 never asked about a circuit itself; Q4 was one driver's stats at Monaco, while this "
                     "ranks the winners at any circuit and adds location, races held, first/last race)",
        "examples": [
            "Where is the Suzuka circuit?",
            "How many Grands Prix have been held at Monza?",
            "When was the first race at Silverstone?",
            "Who has won the most races at Interlagos?",
        ],
    },
    "qualifying_grid": {
        "row": "Qualifying and grid",
        "description": "Pole positions, Q3 appearances, qualifying position, "
                       "or places gained from grid to finish.",
        "required": [],                 # needs race OR driver(+season): checked in code
        "optional": ["race", "driver", "season", "year_from", "year_to"],
        "metrics": ["pole", "poles_count", "q3_appearances", "grid_gain"],
        "hops": "Qualifying->Race, Qualifying->Driver; Result (grid vs positionOrder)",
        "new_vs_m2": "new",
        "examples": [
            "Who took pole at the 2023 Monaco Grand Prix?",
            "How many pole positions did Hamilton get in 2015?",
            "Which driver gained the most places from the grid at Monza in 2021?",
            "How many times did Norris reach Q3 in 2022?",
        ],
    },
    "pit_stops": {
        "row": "Pit stops and strategy",
        "description": "Fastest stops, number of stops, or average stop time in a race "
                       "(data from 2011 only).",
        "required": ["race"],
        "optional": ["driver", "constructor"],
        "metrics": ["fastest", "stops_per_driver", "avg_stops", "team_avg_duration"],
        "hops": "PitStop->Race, PitStop->Driver; team via (Driver)<-Result->Constructor in same race",
        "new_vs_m2": "new",
        "examples": [
            "What was the fastest pit stop at the 2023 Qatar Grand Prix?",
            "How many pit stops did Verstappen make at the 2022 Hungarian Grand Prix?",
            "What was the average number of stops per driver at the 2021 Brazilian Grand Prix?",
            "Which team had the quickest average pit stop at the 2019 Monaco Grand Prix?",
        ],
    },
    "season_history": {
        "row": "Season and history",
        "description": "Season-level facts: most podiums or wins, number of drivers or races in a season, "
                       "the points leader, or drivers who changed teams between two seasons.",
        "required": ["season"],         # or a year range (team changes): checked in code
        "optional": ["year_from", "year_to"],
        "metrics": ["most_podiums", "most_wins", "driver_count", "race_count", "points_leader", "team_changes"],
        "hops": "Season<-Race<-Result->Driver (Result->Race->Season)",
        "new_vs_m2": "partly (podium/win leaders and driver/race counts are new; the points leader reuses "
                     "M2 Q1 and team changes reuse M2 Q5, so it is NOT counted among the new intents)",
        "examples": [
            "Who got the most podiums in 2005?",
            "How many different drivers raced in 1985?",
            "How many races were held in the 2024 season?",
            "Which drivers changed teams between 2020 and 2021?",
        ],
    },
    # ------------------------------------------------------------------ special intents (2)
    "podium_prediction": {
        "row": "Prediction",
        "description": "Predict whether a driver finishes on the podium in a race, "
                       "using the saved Milestone 1 model.",
        "required": ["driver"],
        "optional": ["race", "season"],
        "metrics": [],
        "hops": "none for the prediction; graph facts before the race date for the explanation",
        "new_vs_m2": "new",
        "examples": [
            "Predict Norris at the 2024 Miami Grand Prix",
            "Will Leclerc get a podium at the 2024 Monaco Grand Prix?",
            "What are Verstappen's chances of a top 3 at the 2024 Spanish Grand Prix?",
            "Could Piastri finish on the podium in Monza 2024 starting P5?",
        ],
    },
    "out_of_scope": {
        "row": "Out of scope",
        "description": "Anything the graph cannot answer: non-F1 topics, opinions, data the graph "
                       "does not hold (lap-by-lap times, lap records, standings tables, weather, salaries, 2025+).",
        "required": [],
        "optional": [],
        "metrics": [],
        "hops": "none (no retrieval trace)",
        "new_vs_m2": "new (no M2 query: the assistant refuses instead of querying)",
        "examples": [
            "What's the capital of France?",
            "Who is the best F1 driver of all time?",
            "What is the lap record at Monza?",
            "How much does Verstappen earn per year?",
        ],
    },
}

GRAPH_INTENTS = [k for k in INTENTS if k not in ("podium_prediction", "out_of_scope")]
TRACE_HIDDEN = {"out_of_scope"}            # no retrieval trace for these


if __name__ == "__main__":                 # python intents.py: check the Section 2.a counts
    new = [k for k, v in INTENTS.items() if v["new_vs_m2"].startswith("new")]
    multi_hop = ["driver_stats", "circuit_facts", "season_history", "pit_stops", "head_to_head"]
    multi_entity = [k for k, v in INTENTS.items() if len(v["required"]) + len(v["optional"]) >= 2
                    and k not in ("podium_prediction",)]
    print(f"intents: {len(INTENTS)} (need >= 10)")
    print(f"new vs the 5 M2 queries: {len(new)} (need >= 6): {new}")
    print(f"multi-hop (>= 2 hops): {multi_hop} (need >= 3)")
    print(f"take more than one entity: {multi_entity} (need >= 2)")
    print(f"4 examples each: {all(len(v['examples']) == 4 for v in INTENTS.values())}")

