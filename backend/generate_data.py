import pandas as pd
import numpy as np

np.random.seed(42)

rows = 500

data = {
    "study_hours": np.random.randint(1, 10, rows),
    "attendance": np.random.randint(40, 100, rows),
    "previous_marks": np.random.randint(30, 95, rows),
    "assignments": np.random.randint(1, 10, rows),
    "sleep_hours": np.random.randint(4, 9, rows),
}

df = pd.DataFrame(data)

df["final_marks"] = (
    df["study_hours"] * 5 +
    df["attendance"] * 0.3 +
    df["previous_marks"] * 0.4 +
    df["assignments"] * 2 -
    df["sleep_hours"] * 1.5 +
    np.random.normal(0, 5, rows)
)

df["final_marks"] = df["final_marks"].clip(0, 100)

df.to_csv("data.csv", index=False)

print("500 rows dataset created successfully!")
