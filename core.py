"""
core.py  -  the "brain" of BranchPulse.
The dashboard (app.py) calls the functions in this file.

Parts:
  1. load_data()        read the CSV files
  2. train_model()      learn to predict footfall (customers per hour)
  3. forecast_day()     predict footfall for every branch and hour of a date
  4. analyze()          find bottlenecks (overloaded branch-hours)
  5. recommend()        suggest actions + explain WHY
  6. simulate_wait()    what-if: add staff and see new waiting time
  7. feedback_insights() summarize customer comments
"""
import math
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
HOURS = list(range(9, 17))
FEATURES = ["branch_id", "hour", "weekday", "is_month_end", "day"]


# ---------------------------------------------------------------- 1. LOAD
def load_data():
    required_files = [
        "hourly_summary.csv",
        "visits.csv",
        "staff.csv",
        "feedback.csv"
    ]

    missing = [
        file for file in required_files
        if not (DATA_DIR / file).is_file()
    ]

    if missing:
        raise FileNotFoundError(
            f"Missing CSV files: {missing}. Expected folder: {DATA_DIR}"
        )

    summary = pd.read_csv(
        DATA_DIR / "hourly_summary.csv",
        parse_dates=["date"]
    )
    visits = pd.read_csv(
        DATA_DIR / "visits.csv",
        parse_dates=["date"]
    )
    staff = pd.read_csv(
        DATA_DIR / "staff.csv",
        parse_dates=["date"]
    )
    feedback = pd.read_csv(
        DATA_DIR / "feedback.csv",
        parse_dates=["date"]
    )

    return summary, visits, staff, feedback
# ---------------------------------------------------------------- 1. LOAD
def load_data():
    required_files = [
        "hourly_summary.csv",
        "visits.csv",
        "staff.csv",
        "feedback.csv"
    ]

    missing = [
        file for file in required_files
        if not (DATA_DIR / file).is_file()
    ]

    if missing:
        raise FileNotFoundError(
            f"Missing CSV files: {missing}. Expected folder: {DATA_DIR}"
        )

    summary = pd.read_csv(
        DATA_DIR / "hourly_summary.csv",
        parse_dates=["date"]
    )
    visits = pd.read_csv(
        DATA_DIR / "visits.csv",
        parse_dates=["date"]
    )
    staff = pd.read_csv(
        DATA_DIR / "staff.csv",
        parse_dates=["date"]
    )
    feedback = pd.read_csv(
        DATA_DIR / "feedback.csv",
        parse_dates=["date"]
    )

    return summary, visits, staff, feedback
  # --------------------------------------------------------- BRANCH INFO
def branch_info(summary, visits, staff):
    info = {}

    for branch in sorted(summary["branch"].dropna().unique()):
        branch_visits = visits[visits["branch"] == branch]
        branch_staff = staff[staff["branch"] == branch]

        avg_service = branch_visits["service_min"].mean()
        total_counters = branch_staff["counters_total"].median()

        if pd.isna(avg_service) or avg_service <= 0:
            avg_service = 5.0

        if pd.isna(total_counters) or total_counters < 1:
            total_counters = 1

        service_types = (
            branch_visits["service_type"]
            .fillna("")
            .astype(str)
            .str.lower()
        )

        digital_share = service_types.str.contains(
            "passbook|kyc|digital|mobile|online",
            regex=True
        ).mean()

        appointment_share = (
            branch_visits["is_appointment"].astype(float).mean()
        )

        info[branch] = {
            "avg_service_min": float(avg_service),
            "total_counters": int(round(total_counters)),
            "digital_share": float(digital_share),
            "appointment_share": float(appointment_share)
        }

    return info
  def train_model(summary):
    """Train on the first 3 weeks, test on the last week, then retrain on everything.
    Returns (model, branch_ids, metrics)."""
    branch_ids = {b: i for i, b in enumerate(sorted(summary.branch.unique()))}
    df = _add_features(summary, branch_ids)

    cutoff = df.date.max() - pd.Timedelta(days=6)
    train, test = df[df.date < cutoff], df[df.date >= cutoff]

    model = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.08, random_state=0)
    model.fit(train[FEATURES], train["footfall"])
    pred = model.predict(test[FEATURES]).clip(min=0)

    # simple baseline = average footfall for same branch + weekday + hour
    base = train.groupby(["branch_id", "weekday", "hour"])["footfall"].mean().rename("base")
    test = test.join(base, on=["branch_id", "weekday", "hour"])
    base_pred = test["base"].fillna(train["footfall"].mean())

    metrics = {
        "model_mae": round(mean_absolute_error(test["footfall"], pred), 2),
        "baseline_mae": round(mean_absolute_error(test["footfall"], base_pred), 2),
    }
    model.fit(df[FEATURES], df["footfall"])          # final model uses all data
    return model, branch_ids, metrics


# --------------------------------------------------------- 3. FORECAST
def forecast_day(model, branch_ids, date):
    """Predict customers per branch per hour for one date."""
    date = pd.Timestamp(date)
    rows = [{"branch": b, "date": date, "hour": h} for b in branch_ids for h in HOURS]
    df = _add_features(pd.DataFrame(rows), branch_ids)
    if date.weekday() == 6:                           # Sunday: closed
        df["pred_footfall"] = 0.0
    else:
        df["pred_footfall"] = model.predict(df[FEATURES]).clip(min=0)
    return df[["branch", "date", "hour", "pred_footfall"]]


# -------------------------------------------------------- 4. BOTTLENECKS
def estimate_wait(rho):
    """Average wait in minutes for a given utilization (same idea as the data generator)."""
    rho_eff = min(rho, 0.97)
    return min(90.0, 2 + 6 * rho_eff ** 2 / (1.05 - rho_eff))


def _severity(rho):
    if rho >= 1.0:
        return "Critical"
    if rho >= 0.85:
        return "High"
    if rho >= 0.70:
        return "Watch"
    return "Normal"


def analyze(forecast, info, absent=None):
    """Add counters, utilization, estimated wait and severity to the forecast.
    absent = {branch: number of staff absent} (optional)."""
    absent = absent or {}
    df = forecast.copy()
    df["counters_open"] = df.apply(
        lambda r: max(1, info[r.branch]["total_counters"] - absent.get(r.branch, 0)
                      - (1 if r.hour == 13 else 0)), axis=1)               # lunch dip
    df["utilization"] = df.apply(
        lambda r: r.pred_footfall * info[r.branch]["avg_service_min"] / (r.counters_open * 60), axis=1)
    df["est_wait_min"] = df["utilization"].apply(estimate_wait)
    df["severity"] = df["utilization"].apply(_severity)
    return df


# ------------------------------------------------------ 5. RECOMMEND
def recommend(analysis, info, target_rho=0.75):
    """Turn overloaded branch-hours into clear actions with explanations."""
    recs = []
    problems = analysis[analysis.severity.isin(["High", "Critical"])]
    for _, r in problems.iterrows():
        bi = info[r.branch]
        needed = max(1, math.ceil(r.pred_footfall * bi["avg_service_min"] / (target_rho * 60)) - r.counters_open)
        needed = min(needed, 3)

        # --- find a branch that can lend staff in the same hour
        same_hour = analysis[(analysis.hour == r.hour) & (analysis.branch != r.branch)]
        donors = same_hour[(same_hour.utilization < 0.5) & (same_hour.counters_open - needed >= 2)]
        if len(donors):
            d = donors.sort_values("utilization").iloc[0]
            staff_action = f"Move {needed} staff from {d.branch} (only {d.utilization:.0%} busy) to {r.branch}."
        else:
            staff_action = f"Open {needed} more counter(s) at {r.branch} (use back-office staff)."

        # --- redirect simple requests
        shift = int(round(r.pred_footfall * bi["digital_share"]))
        alt = same_hour.sort_values("est_wait_min")
        alt_txt = f" or to {alt.iloc[0].branch} (est. wait {alt.iloc[0].est_wait_min:.0f} min)" if len(alt) else ""
        redirect = (f"Redirect about {shift} simple requests (passbook, KYC) to the mobile app/self-service{alt_txt}.")

        # --- appointments for long services
        appt = ""
        if bi["appointment_share"] > 0.2:
            appt = "Push loan and account-opening customers to book appointment slots outside this hour."

        new_wait = estimate_wait(r.pred_footfall * bi["avg_service_min"] / ((r.counters_open + needed) * 60))
        why = (f"Forecast: {r.pred_footfall:.0f} customers at {r.hour}:00. "
               f"With {r.counters_open} counters open, utilization is {r.utilization:.0%} "
               f"(estimated wait {r.est_wait_min:.0f} min). Adding {needed} counter(s) brings the wait "
               f"to about {new_wait:.0f} min.")
        recs.append({
            "branch": r.branch, "hour": int(r.hour), "severity": r.severity,
            "utilization": round(r.utilization, 2), "est_wait": round(r.est_wait_min),
            "new_wait": round(new_wait), "staff_action": staff_action,
            "redirect": redirect, "appointment": appt, "why": why,
        })
    recs.sort(key=lambda x: -x["est_wait"])
    return recs


# ------------------------------------------------------- 6. WHAT-IF
def simulate_wait(pred_footfall, avg_service_min, counters_open, extra_staff):
    rho = pred_footfall * avg_service_min / ((counters_open + extra_staff) * 60)
    return rho, estimate_wait(rho)


# --------------------------------------------------- 7. FEEDBACK
TOPICS = {
    "Long waiting": ["wait", "queue", "long"],
    "Staff shortage": ["counter", "staff", "overloaded"],
    "Token/System issue": ["token", "system", "slow"],
}


def feedback_insights(feedback):
    fb = feedback.copy()
    txt = fb["comment"].str.lower()
    for topic, words in TOPICS.items():
        fb[topic] = txt.apply(lambda t: int(any(w in t for w in words)))
    out = fb.groupby("branch").agg(
        comments=("comment", "count"),
        avg_rating=("rating", "mean"),
        **{t: (t, "sum") for t in TOPICS})
    out["avg_rating"] = out["avg_rating"].round(2)
    return out.reset_index()


# ------------------------------------------------ quick self-test
if __name__ == "__main__":
    summary, visits, staff, feedback = load_data()
    info = branch_info(summary, visits, staff)
    model, ids, metrics = train_model(summary)
    print("Model accuracy:", metrics)
    fc = forecast_day(model, ids, "2026-12-14")      # a Monday
    an = analyze(fc, info)
    print(an.sort_values("utilization", ascending=False).head(5).round(2))
    recs = recommend(an, info)
    print(len(recs), "recommendations")
    for r in recs[:2]:
        print(r)
    print(feedback_insights(feedback))
