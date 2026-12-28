"""Step 1: python train.py            (real data: data/flights.csv)
   Practice:  python train.py --sample (made-up data, only to test the app)"""
import sys, joblib, numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score

CATS = ["AIRLINE", "ORIGIN_AIRPORT", "DESTINATION_AIRPORT"]
NUMS = ["MONTH", "DAY_OF_WEEK", "HOUR", "DISTANCE"]

def sample_data(n=20000):
    r = np.random.default_rng(1)
    d = pd.DataFrame({
        "AIRLINE": r.choice(["AA", "DL", "UA", "WN"], n),
        "ORIGIN_AIRPORT": r.choice(["ATL", "ORD", "DFW", "LAX"], n),
        "DESTINATION_AIRPORT": r.choice(["JFK", "SFO", "DEN", "SEA"], n),
        "MONTH": r.integers(1, 13, n), "DAY_OF_WEEK": r.integers(1, 8, n),
        "SCHEDULED_DEPARTURE": r.integers(5, 23, n) * 100,
        "DISTANCE": r.integers(200, 2500, n)})
    d["ARRIVAL_DELAY"] = r.normal((d.SCHEDULED_DEPARTURE / 100 - 14) * 2, 25)
    return d

sample = "--sample" in sys.argv
if sample:
    df = sample_data()
else:
    use = CATS + ["MONTH", "DAY_OF_WEEK", "SCHEDULED_DEPARTURE", "DISTANCE", "ARRIVAL_DELAY"]
    df = pd.read_csv("data/flights.csv", usecols=use, low_memory=False)

df = df.dropna()                      # cancelled/diverted flights have no arrival delay
for c in CATS:
    df[c] = df[c].astype(str)
df = df[df.ORIGIN_AIRPORT.str.len().eq(3) & df.DESTINATION_AIRPORT.str.len().eq(3)]
df = df.sample(min(len(df), 300000), random_state=42)   # keeps laptops happy
df["HOUR"] = df.SCHEDULED_DEPARTURE.astype(int) // 100
y = (df.ARRIVAL_DELAY >= 15).astype(int)                # 1 = delayed
X_train, X_test, y_train, y_test = train_test_split(
    df[CATS + NUMS], y, test_size=0.2, stratify=y, random_state=42)

best, best_auc = None, 0
for name, clf in [("Logistic Regression", LogisticRegression(max_iter=2000)),
                  ("Gradient Boosting", HistGradientBoostingClassifier(random_state=42))]:
    prep = ColumnTransformer([("cat", OrdinalEncoder(handle_unknown="use_encoded_value",
                              unknown_value=-1), CATS)], remainder="passthrough")
    model = make_pipeline(prep, clf).fit(X_train, y_train)
    prob = model.predict_proba(X_test)[:, 1]
    pred = prob >= y_train.mean()     # "higher risk than average"
    auc = roc_auc_score(y_test, prob)
    print(f"{name}: accuracy={accuracy_score(y_test, pred):.2f} "
          f"precision={precision_score(y_test, pred):.2f} "
          f"recall={recall_score(y_test, pred):.2f} ROC-AUC={auc:.2f}")
    if auc > best_auc:
        best, best_auc = model, auc

routes = df.groupby(["ORIGIN_AIRPORT", "DESTINATION_AIRPORT"]).DISTANCE.median()
joblib.dump({"model": best, "routes": routes.to_dict(), "average": float(y.mean()),
             "airlines": sorted(df.AIRLINE.unique()), "sample": sample}, "model.pkl")
print("Saved model.pkl")
