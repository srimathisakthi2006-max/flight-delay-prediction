"""Run once: python stats.py  (makes stats.json for the dashboard charts)"""
import json, pandas as pd

cols = ["MONTH", "AIRLINE", "ORIGIN_AIRPORT", "SCHEDULED_DEPARTURE", "ARRIVAL_DELAY"]
df = pd.read_csv("data/flights.csv", usecols=cols, low_memory=False).dropna()
df = df[df.ORIGIN_AIRPORT.astype(str).str.len() == 3]   # same filter as train.py
df["LATE"] = (df.ARRIVAL_DELAY >= 15) * 100
df["HOUR"] = df.SCHEDULED_DEPARTURE.astype(int) // 100

def rate(col):
    g = df.groupby(col).LATE.agg(["mean", "size"])
    g = g[g["size"] >= 1000]                              # skip tiny groups
    return [[str(k), round(float(v), 1)] for k, v in g["mean"].items()]

json.dump({"flights": len(df), "late": round(float(df.LATE.mean()), 1),
           "hour": rate("HOUR"), "month": rate("MONTH"), "airline": rate("AIRLINE")},
          open("stats.json", "w"))
print("Saved stats.json")
