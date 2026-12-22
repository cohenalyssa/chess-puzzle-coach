import chess
import pandas as pd

from explore import DATA_PATH, load_puzzles

def puzzle_position(fen, moves):
    """Return the board the solver sees"""
    board = chess.Board(fen)
    first_move = moves.split()[0]
    board.push_uci(first_move)
    return board

def first_move_is_check(board, moves):
    second_move = chess.Move.from_uci(moves.split()[1])
    if board.gives_check(second_move):
        return 1
    else:
        return 0

def extract_features(fen, moves):
    board = puzzle_position(fen, moves)
    return {
        "num_pieces" : len(board.piece_map()),
        "num_legal_moves" : board.legal_moves.count(),
        "solution_length" : len(moves.split()[1:]),
        "first_move_check" : first_move_is_check(board, moves) 
    }

def build_feature_table(df):
    rows = []
    for fen, moves in zip(df["FEN"], df["Moves"]):
        rows.append(extract_features(fen, moves))
    return pd.DataFrame(rows)

if __name__ == "__main__":
    df = load_puzzles(DATA_PATH, n_rows=1000)
    features = build_feature_table(df)
    print(features.head())
    print(features.shape)
    # fen = chess.STARTING_FEN
    # print(extract_features(fen, "e2e4 e7e5"))
