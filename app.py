"""python app.py  then open http://127.0.0.1:5000"""
import json, os
from datetime import date
import joblib, pandas as pd
from flask import Flask, render_template, request

app = Flask(__name__)
m = joblib.load("model.pkl")
stats = json.load(open("stats.json")) if os.path.exists("stats.json") else None
routes = {}                                   # origin -> list of destinations
for o, d in sorted(m["routes"]):
    routes.setdefault(o, []).append(d)

@app.route("/", methods=["GET", "POST"])
def home():
    f, result, error = request.form, None, None
    if request.method == "POST":
        try:
            o, d = f["origin"], f["destination"]
            day = date.fromisoformat(f["date"])
            row = pd.DataFrame([{"AIRLINE": f["airline"], "ORIGIN_AIRPORT": o,
                "DESTINATION_AIRPORT": d, "MONTH": day.month, "DAY_OF_WEEK": day.isoweekday(),
                "HOUR": int(f["time"][:2]), "DISTANCE": m["routes"][(o, d)]}])
            p = float(m["model"].predict_proba(row)[0, 1])
            avg = m["average"]
            level = "High" if p >= 1.5 * avg else "Medium" if p >= avg else "Low"
            result = {"pct": round(p * 100), "avg": round(avg * 100), "level": level}
        except (ValueError, KeyError):
            error = "Check the route, date and time, then try again."
    return render_template("index.html", airlines=m["airlines"], routes=routes,
                           f=f, result=result, error=error, stats=stats)

if __name__ == "__main__":
    app.run(debug=True)
