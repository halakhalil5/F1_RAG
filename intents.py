"""
intents.py - the ONE agreed list of intents for Milestone 3 (draft for the team meeting).

Every part imports from here:
  Member 1: labels for both classifiers + required entities (what to ask for when missing)
  Member 2: which templates each intent needs
  Member 3: intent names/descriptions in the prompt context
  Member 4: what the UI shows, and which intents skip the retrieval trace

Data limits that affect these intents (from the dataset / M2 graph):
  - seasons 1950-2024 only; points = Grand Prix only (no sprints)
  - Qualifying nodes exist from 1994; PitStop nodes from 2011
  - PitStop has NO link to Constructor: the team comes from the same driver's Result in that race
"""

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
        "description": "A driver's points, wins, podiums, starts or average finish, "
                       "optionally in one season, a year range, or at one circuit.",
        "required": ["driver"],
        "optional": ["season", "year_from", "year_to", "circuit"],
        "metrics": ["points", "wins", "podiums", "starts", "avg_finish"],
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
            "Alonso vs Hamilton in 2007, who came out on top?",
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
        "new_vs_m2": "mostly new (M2 Q2 reliability becomes one template)",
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
                       "or how many cars retired.",
        "required": ["race"],          # from Grand Prix name + year
        "optional": ["driver"],
        "metrics": ["winner", "podium", "driver_finish", "retirements"],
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
        "new_vs_m2": "new",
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
        "description": "Season-level facts: Grand Prix points leader, drivers or races in a season, "
                       "drivers who changed teams between two seasons.",
        "required": ["season"],        # team changes use year_from/year_to instead
        "optional": ["year_from", "year_to"],
        "metrics": ["points_leader", "driver_count", "race_count", "team_changes"],
        "hops": "Result->Race->Season, Result->Constructor",
        "new_vs_m2": "mostly new (M2 Q5 team changes becomes one template)",
        "examples": [
            "Who scored the most Grand Prix points in 2016?",
            "How many different drivers raced in 1985?",
            "Which drivers changed teams between 2020 and 2021?",
            "How many races were held in the 2024 season?",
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
                       "does not hold (lap times, standings tables, weather, salaries, 2025+).",
        "required": [],
        "optional": [],
        "metrics": [],
        "hops": "none (no retrieval trace)",
        "new_vs_m2": "n/a",
        "examples": [
            "What's the capital of France?",
            "Who is the best F1 driver of all time?",
            "What was Hamilton's fastest lap time in Monaco 2019?",
            "How much does Verstappen earn per year?",
        ],
    },
}

GRAPH_INTENTS = [k for k in INTENTS if k not in ("podium_prediction", "out_of_scope")]
TRACE_HIDDEN = {"out_of_scope"}            # no retrieval trace for these


def check_requirements():
    """Prints how the agreed list meets the brief's counting rules."""
    assert len(INTENTS) >= 10, "need at least 10 intents"
    rows = {v["row"] for v in INTENTS.values()}
    needed = {"Driver performance", "Constructor performance", "Head-to-head", "Race and circuit facts",
              "Qualifying and grid", "Pit stops and strategy", "Season and history"}
    assert needed <= rows, f"missing table rows: {needed - rows}"
    for name, spec in INTENTS.items():
        assert len(spec["examples"]) >= 4, f"{name} needs 4 example questions"
    multi_entity = [k for k in GRAPH_INTENTS if len(INTENTS[k]["required"]) >= 2
                    or k in ("race_result", "pit_stops")]   # race = GP name + year
    print("intents:", len(INTENTS), "| graph intents:", len(GRAPH_INTENTS))
    print("multi-entity:", multi_entity)
    print("new vs M2:", [k for k, v in INTENTS.items() if v["new_vs_m2"].startswith(("new", "mostly"))])


if __name__ == "__main__":
    check_requirements()
