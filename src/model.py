from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error
from sklearn.ensemble import HistGradientBoostingRegressor
from explore import DATA_PATH, load_puzzles
from features import build_feature_table

df = load_puzzles(DATA_PATH, n_rows=100000)
features = build_feature_table(df)
features["Rating"] = df["Rating"]

# second_move_capture (n = 100,000): error 425.5 -> 425.0, negligible, kept anyway
X = features[["num_pieces", "num_legal_moves", "solution_length", "first_move_check", 
              "second_move_capture"]]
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
# Model error: 425.488388403541
# Baseline error: 548.4536852470313

X_fit, X_val, y_fit, y_val = train_test_split(X_train, y_train, test_size = 0.25, random_state = 50)
tree_model = HistGradientBoostingRegressor(random_state = 50)
tree_model.fit(X_fit, y_fit)
tree_predictions = tree_model.predict(X_val)
tree_linear_model = LinearRegression()
tree_linear_model.fit(X_fit, y_fit)
tree_linear_predictions = tree_linear_model.predict(X_val)
print("Linear:", root_mean_squared_error(y_val, tree_linear_predictions))
print("Tree:", root_mean_squared_error(y_val, tree_predictions))
# Validation error (n = 100,000, 5 features): linear error --> 421.8388448479479 = 421.8, 
# tree --> 407.0248398877591 = 407.0






