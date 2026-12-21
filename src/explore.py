from pathlib import Path
import matplotlib.pyplot as plt 
import pandas as pd 

from matplotlib import colors

DATA_PATH = Path(__file__).parent.parent/"data"/"lichess_db_puzzle.csv.zst"

def load_puzzles(path, n_rows=100_000):
    """Read the first n_rows puzzles"""
    return pd.read_csv(path, nrows=n_rows)

def summarize_ratings(df):
    ratings = df['Rating']
    print(f"Mean: {ratings.mean(): .1f}")
    print(f"Standard Deviation: {ratings.std(): .1f}")

def plot_ratings(df):
    plt.hist(df['Rating'], bins=40 )
    plt.xlabel("Rating")
    plt.ylabel("Number of Puzzles")
    plt.title("Puzzles in Each Rating Range")
    plt.show()

def main():
    df = load_puzzles(DATA_PATH)
    print(df.head())
    summarize_ratings(df)
    plot_ratings(df)

if __name__ == "__main__":
    main()