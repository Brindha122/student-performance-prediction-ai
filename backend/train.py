import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_squared_error, accuracy_score
import joblib

df = pd.read_csv("data.csv")

df["pass"] = df["final_marks"].apply(lambda x: 1 if x >= 40 else 0)

X = df[["study_hours","attendance","previous_marks","assignments","sleep_hours"]]

# ---------------- Regression ----------------
y_reg = df["final_marks"]

X_train, X_test, y_train, y_test = train_test_split(X, y_reg, test_size=0.2, random_state=42)

lr = LinearRegression()
rf_reg = RandomForestRegressor()

lr.fit(X_train, y_train)
rf_reg.fit(X_train, y_train)

print("Linear Regression MSE:", mean_squared_error(y_test, lr.predict(X_test)))
print("Random Forest MSE:", mean_squared_error(y_test, rf_reg.predict(X_test)))

joblib.dump(rf_reg, "regression_model.pkl")

# ---------------- Classification ----------------
y_clf = df["pass"]

X_train, X_test, y_train, y_test = train_test_split(X, y_clf, test_size=0.2, random_state=42)

log = LogisticRegression(max_iter=1000)
rf_clf = RandomForestClassifier()

log.fit(X_train, y_train)
rf_clf.fit(X_train, y_train)

print("Logistic Accuracy:", accuracy_score(y_test, log.predict(X_test)))
print("RF Accuracy:", accuracy_score(y_test, rf_clf.predict(X_test)))

joblib.dump(rf_clf, "classification_model.pkl")

print("Models trained and saved successfully!")
