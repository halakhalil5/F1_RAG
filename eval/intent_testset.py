"""
Labelled intent set (Section 1.a): 70 questions, 7 per intent, including out-of-scope.
Phrased differently from f1rag/intent_bank.py (the examples used to build the classifiers).
Follow-up items carry the previous intent as context: (question, gold, last_intent).
"""

INTENT_TESTSET: list[tuple[str, str, str | None]] = [
    # driver_stats
    ("What's Max Verstappen's points tally for 2023?", "driver_stats", None),
    ("Give me Kimi Raikkonen's total number of race victories", "driver_stats", None),
    ("How did Nico Rosberg usually finish at Suzuka on average?", "driver_stats", None),
    ("Count the top-three finishes George Russell had in 2024", "driver_stats", None),
    ("How many Grands Prix did Jenson Button start in his career?", "driver_stats", None),
    ("Senna's victories from 1988 to 1991?", "driver_stats", None),
    ("Did Bottas score many points in 2019? Give me the number", "driver_stats", None),
    # head_to_head
    ("Between Hamilton and Rosberg, who beat the other more often at Mercedes?", "head_to_head", None),
    ("Russell or Hamilton in 2023 - who had the upper hand in races?", "head_to_head", None),
    ("In qualifying, did Vettel or Webber come out ahead more often?", "head_to_head", None),
    ("Teammate record: Button against Hamilton at McLaren", "head_to_head", None),
    ("Give me the Prost versus Senna head to head", "head_to_head", None),
    ("Ocon compared to Gasly at Alpine", "head_to_head", None),
    ("Which of Bottas and Zhou finished in front more?", "head_to_head", None),
    # constructor_performance
    ("What was Mercedes' points haul in 2016?", "constructor_performance", None),
    ("Who were Ferrari's race drivers in 2010?", "constructor_performance", None),
    ("How often did Haas cars reach the finish between 2016 and 2020?", "constructor_performance", None),
    ("Number of Grand Prix victories for Williams in 1992", "constructor_performance", None),
    ("Did Alpine have a lot of DNFs from 2021 to 2023?", "constructor_performance", None),
    ("redbull total points 2022", "constructor_performance", None),
    ("Which drivers did McLaren field in 2023?", "constructor_performance", None),
    # race_result
    ("Who took the victory at the 2008 Singapore Grand Prix?", "race_result", None),
    ("Name the top three finishers of the 2012 Brazilian GP", "race_result", None),
    ("What position did Alonso end up in at the 2023 Bahrain Grand Prix?", "race_result", None),
    ("How many drivers failed to finish the 2011 Canadian Grand Prix?", "race_result", None),
    ("Who took the chequered flag first at the 2020 Italian Grand Prix?", "race_result", None),
    ("Show me the podium of the 1998 Belgian Grand Prix", "race_result", None),
    ("What was Leclerc's final classification at the 2022 Spanish Grand Prix?", "race_result", None),
    # circuit_facts
    ("Which country hosts the Hungaroring?", "circuit_facts", None),
    ("How many world championship races has Spa staged?", "circuit_facts", None),
    ("When did F1 last visit Istanbul Park?", "circuit_facts", None),
    ("Which driver has the most wins at the Circuit Gilles Villeneuve?", "circuit_facts", None),
    ("What city is the Albert Park track in?", "circuit_facts", None),
    ("When did Zandvoort host its first world championship Grand Prix?", "circuit_facts", None),
    ("At Hockenheim, which driver has the best winning record?", "circuit_facts", None),
    # qualifying_grid
    ("Who started on pole for the 2018 Abu Dhabi Grand Prix?", "qualifying_grid", None),
    ("Number of poles Vettel collected in 2011", "qualifying_grid", None),
    ("Which driver made up the most positions at the 2022 Belgian Grand Prix?", "qualifying_grid", None),
    ("How often did Albon get into Q3 in 2023?", "qualifying_grid", None),
    ("What was Russell's qualifying position at the 2024 British Grand Prix?", "qualifying_grid", None),
    ("Who was fastest in qualifying at the 2021 Monaco Grand Prix?", "qualifying_grid", None),
    ("How many pole positions did Leclerc take between 2019 and 2022?", "qualifying_grid", None),
    # pit_stops
    ("Which stop was the quickest at the 2022 Dutch Grand Prix?", "pit_stops", None),
    ("How many times did Hamilton pit during the 2021 Abu Dhabi Grand Prix?", "pit_stops", None),
    ("On average how many stops did drivers make at the 2016 Chinese Grand Prix?", "pit_stops", None),
    ("Which constructor's pit crew was fastest on average at the 2023 Japanese Grand Prix?", "pit_stops", None),
    ("Fastest pit stop of the 2012 European Grand Prix", "pit_stops", None),
    ("Did Norris stop twice at the 2024 Miami Grand Prix?", "pit_stops", None),
    ("Pit stop count per driver in the 2019 German Grand Prix", "pit_stops", None),
    # season_history
    ("Which driver ended 2005 with the biggest Grand Prix points total?", "season_history", None),
    ("How many rounds did the 1976 season have?", "season_history", None),
    ("List the drivers who moved to a new team between 2018 and 2019", "season_history", None),
    ("How many drivers competed in 1990?", "season_history", None),
    ("Who topped the points in the 2012 season?", "season_history", None),
    ("Which drivers switched teams from 2023 to 2024?", "season_history", None),
    ("How many Grands Prix were on the 1961 calendar?", "season_history", None),
    # podium_prediction
    ("Is Russell going to make the podium at the 2024 Las Vegas Grand Prix?", "podium_prediction", None),
    ("Podium odds for Sainz at the 2024 Mexico City Grand Prix", "podium_prediction", None),
    ("Predict whether Hamilton finishes top three at Silverstone 2024 from P2 on the grid", "podium_prediction", None),
    ("Would Alonso get a podium at the 2023 Saudi Arabian Grand Prix if he qualified 3rd?", "podium_prediction", None),
    ("How likely is Perez to finish in the top 3 at the 2024 Bahrain Grand Prix?", "podium_prediction", None),
    ("Use the model to forecast Norris at Zandvoort in 2024", "podium_prediction", None),
    ("What's the probability that Leclerc reaches the podium in Monaco 2024?", "podium_prediction", None),
    # out_of_scope
    ("What is the tallest mountain in Africa?", "out_of_scope", None),
    ("Which F1 driver is the most talented in your opinion?", "out_of_scope", None),
    ("What was the lap record at Monza in 2020?", "out_of_scope", None),
    ("Which tyre compounds did Ferrari pick at the 2022 British Grand Prix?", "out_of_scope", None),
    ("How much is Lewis Hamilton paid by Ferrari?", "out_of_scope", None),
    ("Who will be world champion in 2026?", "out_of_scope", None),
    ("Can you recommend a good pizza place?", "out_of_scope", None),
]

# Follow-ups: the message names no intent of its own -> the cached intent must be kept.
FOLLOWUP_TESTSET: list[tuple[str, str, str | None]] = [
    ("And in 2020?", "driver_stats", "driver_stats"),
    ("What about Norris?", "driver_stats", "driver_stats"),
    ("2021?", "constructor_performance", "constructor_performance"),
    ("And the 2018 one?", "race_result", "race_result"),
    ("How about Ferrari?", "constructor_performance", "constructor_performance"),
    ("What about the capital of Spain?", "out_of_scope", "driver_stats"),
]

# Held-out set: written AFTER all tuning (classifier rules, bank, thresholds) was finished and never used to
# change the classifiers. It measures how well they generalise to new wording; its errors are NOT fixed.
HELDOUT_TESTSET: list[tuple[str, str, str | None]] = [
    ("What did Vettel achieve in 2013?", "driver_stats", None),
    ("Show Alonso's numbers for 2012 against 2013", "driver_stats", None),
    ("Which of the two Ferrari drivers was quicker over a race in 2019, Vettel or Leclerc?", "head_to_head", None),
    ("Ferrari's win count in 2004", "constructor_performance", None),
    ("How dependable were Haas cars in 2018?", "constructor_performance", None),
    ("Who stood on the top step at the 2017 Mexican Grand Prix?", "race_result", None),
    ("Give me the top three from the 2008 Brazilian Grand Prix", "race_result", None),
    ("In which country is Interlagos?", "circuit_facts", None),
    ("When was the last race held at Magny-Cours?", "circuit_facts", None),
    ("Who started first at the 2018 Austrian Grand Prix?", "qualifying_grid", None),
    ("How many times was Senna on pole in 1989?", "qualifying_grid", None),
    ("Which car spent the least time in the pits at the 2022 Dutch Grand Prix?", "pit_stops", None),
    ("How many times did Hamilton pit at the 2021 Russian Grand Prix?", "pit_stops", None),
    ("Who topped the points table in 1998?", "season_history", None),
    ("How many drivers took part in the 2010 season?", "season_history", None),
    ("Estimate Russell's podium chances at the 2024 Austrian Grand Prix", "podium_prediction", None),
    ("Is Norris likely to make the podium at Monza 2024?", "podium_prediction", None),
    ("What engine does Mercedes use?", "out_of_scope", None),
    ("Who is the most popular F1 driver on Instagram?", "out_of_scope", None),
    ("What's the best restaurant in Monaco?", "out_of_scope", None),
]
