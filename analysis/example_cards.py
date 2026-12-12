"""Explanation cards for the paper's example box (final model, exact SHAP, same rules as the BabyBloom notebook).
Usage: python -I example_cards.py <UCI csv> <final model.joblib>"""
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
import shap

warnings.filterwarnings("ignore")
F = ["Age", "SystolicBP", "DiastolicBP", "BS", "BodyTemp", "HeartRate"]
ORDER = ["low risk", "mid risk", "high risk"]
df = pd.read_csv(sys.argv[1]).drop_duplicates().reset_index(drop=True)
model = joblib.load(sys.argv[2])
bg = shap.sample(pd.DataFrame(df[F].to_numpy(dtype=float), columns=F), 50, random_state=11).to_numpy()
ex = shap.explainers.Exact(lambda d: model.predict_proba(np.asarray(d))[:, 2], shap.maskers.Independent(bg, max_samples=50))
NAMES = {"Age": "age", "SystolicBP": "systolic BP", "DiastolicBP": "diastolic BP", "BS": "blood sugar", "BodyTemp": "body temperature", "HeartRate": "heart rate"}
UNITS = {"Age": "years", "SystolicBP": "mmHg", "DiastolicBP": "mmHg", "BS": "mmol/L", "BodyTemp": "°F", "HeartRate": "bpm"}


def status(f, v):
    if f == "SystolicBP":
        return (True, "in the hypertension range (140 mmHg or more)") if v >= 140 else (False, "slightly elevated") if v >= 120 else (False, "normal")
    if f == "DiastolicBP":
        return (True, "in the hypertension range (90 mmHg or more)") if v >= 90 else (False, "slightly elevated") if v >= 80 else (False, "normal")
    if f == "BS":
        return (True, "high (7.8 mmol/L or more)") if v >= 7.8 else (False, "normal")
    if f == "BodyTemp":
        return (True, "a fever (100.4 °F or more)") if v >= 100.4 else (False, "normal")
    if f == "HeartRate":
        return (True, "fast (more than 100 bpm)") if v > 100 else (False, "normal")
    return (True, "in a higher-risk age group (under 20 or 35+)") if (v < 20 or v >= 35) else (False, "in the lower-risk age group")


def card(r):
    x = np.array([[r[f] for f in F]], dtype=float)
    p = model.predict_proba(x)[0]
    phi = ex(x).values[0]
    out = [f"Reading: " + ", ".join(f"{f}={r[f]:g}" for f in F), f"Predicted risk: {ORDER[int(p.argmax())].upper()} ({p.max():.0%})"]
    fired = False
    for j in np.argsort(-np.abs(phi))[:3]:
        f, v = F[j], r[F[j]]
        ab, msg = status(f, v)
        if ab and phi[j] <= 0:
            fired = True
            out.append(f"  - Your {NAMES[f]} of {v:g} {UNITS[f]} is {msg}. Please mention it to your doctor.   [safety rule; SHAP {phi[j]:+.3f}]")
        else:
            out.append(f"  - Your {NAMES[f]} of {v:g} {UNITS[f]} is {msg}; this pushed your result toward {'higher' if phi[j] > 0 else 'lower'} risk.   [SHAP {phi[j]:+.3f}]")
    return "\n".join(out), fired


print(card({"Age": 40, "SystolicBP": 150, "DiastolicBP": 100, "BS": 15.0, "BodyTemp": 98, "HeartRate": 86})[0], "\n")
# first real record (in file order) where the safety rule fires
for _, r in df.iterrows():
    txt, fired = card(r)
    if fired:
        print(txt, "\n  true label:", r.RiskLevel)
        break
