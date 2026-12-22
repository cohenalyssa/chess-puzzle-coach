from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error
from explore import DATA_PATH, load_puzzles
from features import build_feature_table

df = load_puzzles(DATA_PATH, n_rows=1000)
features = build_feature_table(df)
features["Rating"] = df["Rating"]

X = features[["num_pieces", "num_legal_moves", "solution_length", "first_move_check"]]
y = features["Rating"]

# TEST_SIZE = 0.25
# RANDOM_STATE = 50
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=50)
print(X_train.shape, X_test.shape)

model = LinearRegression()
model.fit(X_train, y_train)
predictions = model.predict(X_test)

error = root_mean_squared_error(y_test, predictions)
print("Model error:", error)

average = y_train.mean()
baseline = [average]*len(y_test)
print("Baseline error:", root_mean_squared_error(y_test, baseline))
# 








