from fastapi import FastAPI
from fastapi.responses import FileResponse
from explore import DATA_PATH, load_puzzles
from features import puzzle_position

app = FastAPI()
df = load_puzzles(DATA_PATH, n_rows=1000)
puzzle = df.iloc[0]
board = puzzle_position(puzzle["FEN"], puzzle["Moves"])
fen = board.fen()

@app.get("/")
def home():
    return FileResponse("static/index.html")
@app.get("/chess-puzzle-coach")
def get_chess_puzzle_coach():
    return {"id" : puzzle["PuzzleId"], "rating" : int(puzzle["Rating"]), "fen" : fen}
