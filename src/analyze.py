# Question: Do the features relate to difficulty?
# My guess: (harder/easier/no relationship):
#   first move is check: harder
#   solution length: harder the longer the solution, easier if shorter
#   number of legal moves: easier if more legal moves available
#   number of pieces: the more pieces available the easier it is, the less the harder

import pandas as pd

from explore import load_puzzles, DATA_PATH
from features import build_feature_table

df = load_puzzles(DATA_PATH, n_rows=1000)
features = build_feature_table(df)
features["Rating"] = df["Rating"]
print(features.head())

print(features.groupby("first_move_check")["Rating"].mean())
# Result: puzzles that start with check (1) had a lower rating (easier) of 1240.138, vs. 
# those that didn't start with check (0) which had a higher rating (harder) of 1769.886

print(features["solution_length"].corr(features["Rating"]))
# Result: the longer the solution, the higher the difficulty (rating), positive corr 
# of 0.58075854

print(features["num_legal_moves"].corr(features["Rating"]))
# Result: close to zero with a corr -0.0250645, num_legal_moves might mean slightly 
# easier (low rating)

print(features["num_pieces"].corr(features["Rating"]))
# Result: close to zero with corr -0.03829905, num_pieces might mean slighty 
# easier (low rating)





