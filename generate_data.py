"""
generate_data.py  -  Synthetic data for "Intelligent Branch Service Load Optimizer"
Run:  python generate_data.py
Creates 4 CSV files in the folder  data/
  visits.csv          one row per customer visit
  staff.csv           counters open per branch per hour
  feedback.csv        customer comments + rating
  hourly_summary.csv  one row per branch-date-hour (use THIS for forecasting)
"""
import os
import hashlib
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)          # fixed seed = same data every run
os.makedirs("data", exist_ok=True)

# ---------- 1. Settings you can change ----------
BRANCHES = {            # name: (size factor, total counters)
    "Mangalagiri Main": (1.2, 5),
    "Guntur Central":   (1.5, 6),
    "Vijayawada MG Rd": (1.8, 7),
    "Tenali":           (0.8, 4),
    "Amaravati":        (0.6, 3),
}
DATES = pd.date_range("2026-11-01", "2026-11-30")
HOURS = range(9, 17)                      # branch open 9:00 to 17:00

# service type: (average service minutes, probability)
SERVICES = {
    "Cash Deposit/Withdrawal": (5, 0.35),
    "Passbook/Statement":      (4, 0.15),
    "KYC Update":              (15, 0.12),
    "Account Opening":         (25, 0.10),
    "Loan Enquiry":            (30, 0.13),
    "Grievance/Complaint":     (20, 0.05),
    "Cheque/DD Services":      (8, 0.10),
}
SEGMENTS = {"Regular": 0.70, "Senior Citizen": 0.18, "High-Value": 0.12}

HOUR_FACTOR = {9: 0.6, 10: 1.0, 11: 1.5, 12: 1.6, 13: 1.2, 14: 0.9, 15: 1.0, 16: 0.7}
WEEKDAY_FACTOR = {0: 1.4, 1: 1.0, 2: 0.9, 3: 0.95, 4: 1.2, 5: 0.8, 6: 0.0}  # Mon=0

svc_names = list(SERVICES)
svc_avg = np.array([SERVICES[s][0] for s in svc_names])
svc_prob = np.array([SERVICES[s][1] for s in svc_names])
seg_names = list(SEGMENTS)
seg_prob = list(SEGMENTS.values())

visit_rows, staff_rows, summary_rows = [], [], []
visit_id = 1

for branch, (size, total_counters) in BRANCHES.items():
    for d in DATES:
        wd = d.weekday()
        if wd == 6:                       # Sunday closed
            continue
        # salary days (1st-5th) and month end (last 3 days) are busier
        month_end = 1 if (d.day <= 5 or d.day >= 28) else 0
        peak_boost = 1.35 if month_end else 1.0
        # random staff shortage on ~20% of days
        absent = rng.choice([0, 1, 2], p=[0.8, 0.15, 0.05])

        for h in HOURS:
            counters_open = max(1, total_counters - absent - (1 if h in (13,) else 0))  # lunch dip
            lam = 5 * size * HOUR_FACTOR[h] * WEEKDAY_FACTOR[wd] * peak_boost
            n = int(rng.poisson(lam))

            svc_idx = rng.choice(len(svc_names), size=n, p=svc_prob / svc_prob.sum())
            avg_service = svc_avg[svc_idx].mean() if n else 0
            # utilization = work arriving / work capacity
            rho = (n * avg_service) / (counters_open * 60) if n else 0
            rho_eff = min(rho, 0.97)          # cap so waits stay realistic
            base_wait = min(90, 2 + 6 * (rho_eff ** 2) / (1.05 - rho_eff))
            waits = []

            for i in range(n):
                s = svc_idx[i]
                service_min = max(1, rng.normal(svc_avg[s], svc_avg[s] * 0.25))
                wait = max(0, base_wait * rng.lognormal(0, 0.35))
                abandoned = int(wait > 35 and rng.random() < 0.3)
                is_appt = int(svc_names[s] in ("Loan Enquiry", "Account Opening") and rng.random() < 0.4)
                if is_appt:
                    wait *= 0.4          # appointments wait less
                waits.append(wait)
                cid = hashlib.md5(f"cust{rng.integers(1, 5000)}".encode()).hexdigest()[:8]  # anonymized ID
                visit_rows.append([
                    visit_id, branch, d.date(), h, int(rng.integers(0, 60)),
                    svc_names[s], rng.choice(seg_names, p=seg_prob), cid,
                    round(wait, 1), round(service_min, 1), abandoned, is_appt])
                visit_id += 1

            staff_rows.append([branch, d.date(), h, counters_open, total_counters])
            summary_rows.append([
                branch, d.date(), h, wd, month_end, n,
                round(float(np.mean(waits)), 1) if waits else 0,
                round(float(np.percentile(waits, 90)), 1) if waits else 0,
                counters_open, round(rho, 2)])

visits = pd.DataFrame(visit_rows, columns=[
    "visit_id", "branch", "date", "hour", "minute", "service_type",
    "customer_segment", "customer_id", "wait_min", "service_min",
    "abandoned", "is_appointment"])
staff = pd.DataFrame(staff_rows, columns=["branch", "date", "hour", "counters_open", "counters_total"])
summary = pd.DataFrame(summary_rows, columns=[
    "branch", "date", "hour", "weekday", "is_month_end", "footfall",
    "avg_wait_min", "p90_wait_min", "counters_open", "utilization"])

# ---------- 2. Feedback comments (linked to how busy the day was) ----------
BAD = ["Waited too long at the counter", "Only one counter was working", "Long queue for cash deposit",
       "Loan enquiry took very long to get attention", "No proper token display, confusing queue",
       "Staff were overloaded and rushed", "System was slow today"]
GOOD = ["Quick service, very helpful staff", "Short wait, loved the token system",
        "Staff explained everything clearly", "Smooth KYC update, thank you"]
fb_rows = []
day_wait = summary.groupby(["branch", "date"])["avg_wait_min"].mean().reset_index()
for _, r in day_wait.iterrows():
    for _ in range(rng.integers(1, 4)):
        bad = r.avg_wait_min > 12 and rng.random() < 0.75 or rng.random() < 0.1
        text = rng.choice(BAD if bad else GOOD)
        rating = int(rng.integers(1, 3) if bad else rng.integers(4, 6))
        fb_rows.append([r.branch, r.date, rating, text])
feedback = pd.DataFrame(fb_rows, columns=["branch", "date", "rating", "comment"])

# ---------- 3. Save ----------
visits.to_csv("data/visits.csv", index=False)
staff.to_csv("data/staff.csv", index=False)
feedback.to_csv("data/feedback.csv", index=False)
summary.to_csv("data/hourly_summary.csv", index=False)
print("Done!")
print("visits:", len(visits), "| hourly_summary:", len(summary), "| feedback:", len(feedback))
print(summary.sort_values("avg_wait_min", ascending=False).head(5))
