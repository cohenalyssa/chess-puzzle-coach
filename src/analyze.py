# Question: Do the features relate to difficulty?
# My guess: (harder/easier/no relationship):
#   first move is check: harder
#   solution length: harder the longer the solution, easier if shorter
#   number of legal moves: easier if more legal moves available
#   number of pieces: the more pieces available the easier it is, the less the harder

import pandas as pd

from explore import load_puzzles, DATA_PATH
from features import build_feature_table

df = load_puzzles(DATA_PATH, n_rows=100000)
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

print(df["Popularity"].corr(df["Rating"]))
# Result: close to zero with corr -0.0564037, popularity might mean slightly easier

print (df["NbPlays"].corr(df["Rating"]))
# Result: close to zero with corr 0.055240897, number of plays might mean slightly harder

longer = features[features["solution_length"] >= 3]
print(longer.groupby("second_move_capture")["Rating"].mean())
# Result: very small difference,those with capture had 1577.094088, and those 
# without had 1544.400313       


def compare_theme(df, theme):
    has_theme = df["Themes"].str.contains(theme)
    print("With:", df[has_theme]["Rating"].mean())
    print("Without:", df[~has_theme]["Rating"].mean())
    print("Count:", has_theme.sum())

for theme in ["fork", "sacrifice"]:
    print(theme)
    compare_theme(df, theme)
# Fork: 1291 with, 1474 without (easier), n = 2827
# Sacrifice: 1679 with, 1446 without (harder), n = 7598

# has_fork = df["Themes"].str.contains("fork")
# print(features[has_fork]["solution_length"].mean())
# print(features[~has_fork]["solution_length"].mean())
# Result: puzzles with fork moves average a solution 4.111 moves after the opponent's first, 
# while puzzles without fork average a solution 3.5498 moves after the opponent's first

# for length in [3, 4, 5]:
    # same_length = features["solution_length"] == length
    # print(features[same_length & has_fork]["Rating"].mean())
    # print(features[same_length & ~has_fork]["Rating"].mean())
    # print("Fork count:", (same_length & has_fork).sum())
    # print("Puzzles:", len(features), len(df))
    # print("Total forks:", has_fork.sum())






