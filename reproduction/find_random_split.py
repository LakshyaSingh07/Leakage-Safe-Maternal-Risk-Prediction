"""Search for the random_state of the paper's random 80/20 split (Table 2).

A seed is accepted only if several independent models reproduce the paper's accuracies at the same time
(Gaussian NB 57.6%, SVM 59.6%, gradient boosting 73.9%), which rules out a match by chance.
Usage: python -I find_random_split.py <csv> <max_seed>
"""
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
FEATURES = ["Age", "SystolicBP", "DiastolicBP", "BS", "BodyTemp", "HeartRate"]
df = pd.read_csv(sys.argv[1])
X, y = df[FEATURES], df["RiskLevel"]
target = {"GNB": 57.6, "SVM": 59.6, "GB": 73.9}
hits = []
for s in range(int(sys.argv[2])):
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=s)
    acc = lambda m: round((m.fit(X_tr, y_tr).predict(X_te) == y_te).mean() * 100, 1)
    g = acc(GaussianNB())
    if abs(g - target["GNB"]) > 0.15:
        continue
    sv = acc(SVC())
    if abs(sv - target["SVM"]) > 0.15:
        continue
    gb = acc(GradientBoostingClassifier(random_state=11))
    hits.append((s, g, sv, gb))
    print(f"seed {s}: GNB {g}  SVM {sv}  GB {gb}", flush=True)
print("candidate seeds (GNB+SVM match):", len(hits))
print("seeds where GNB, SVM and GB all match:", [h[0] for h in hits if abs(h[3] - target["GB"]) <= 0.15])
