"""Clinically constrained ordinal stacking (CCOS) for maternal risk: low < mid < high.

Inputs are the six raw vital signs (Age, SystolicBP, DiastolicBP, BS, BodyTemp, HeartRate). Age enters as the distance
outside the lower-risk range 20-34 years, so every model input is clinically "higher = riskier".

Two cumulative binary tasks (Frank & Hall): t1 = P(y > low), t2 = P(y > mid). For each task three gradient-boosting
learners with monotone increasing constraints in all inputs (XGBoost, CatBoost, scikit-learn HistGradientBoosting) are
stacked by a meta-learner p = sigmoid(b + sum_j w_j * logit(q_j)) with w_j >= 0, fitted on out-of-fold probabilities.
A non-negative combination of monotone functions is monotone, so P(y > mid) = P(high) can never decrease when a vital sign
rises. Class-balanced sample weights (over the three classes) are used throughout, as in the class-weighted stacking model.
Class probabilities: P(low) = 1 - p1, P(mid) = p1 - p2, P(high) = p2, with p2 <= p1 enforced.
"""
import numpy as np
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from xgboost import XGBClassifier

SEED = 11
MONO = [1, 1, 1, 1, 1, 1]


def clinical_features(X):
    X = np.asarray(X, dtype=float)
    age = X[:, 0]
    age_risk = np.maximum(0.0, 20.0 - age) + np.maximum(0.0, age - 34.0)
    return np.column_stack([age_risk, X[:, 1:]])


def balanced_weights(y3):
    counts = np.bincount(y3, minlength=3).astype(float)
    return (len(y3) / (3.0 * counts))[y3]


def base_learners():
    return [
        lambda: XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, monotone_constraints="(" + ",".join(map(str, MONO)) + ")",
                              random_state=SEED, n_jobs=4, eval_metric="logloss"),
        lambda: CatBoostClassifier(iterations=500, depth=4, learning_rate=0.05, monotone_constraints=MONO, verbose=False,
                                   random_seed=SEED, thread_count=4, allow_writing_files=False),
        lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_depth=3, monotonic_cst=MONO, random_state=SEED),
    ]


class NonNegLogitStack:
    """p = sigmoid(b + sum_j w_j logit(q_j)), w_j >= 0, weighted log-loss with a small L2 penalty."""

    def fit(self, Q, t, w, l2=1e-2):
        L = logit(np.clip(Q, 1e-6, 1 - 1e-6))

        def loss(theta):
            p = np.clip(expit(theta[0] + L @ theta[1:]), 1e-9, 1 - 1e-9)
            return -np.sum(w * (t * np.log(p) + (1 - t) * np.log(1 - p))) / w.sum() + l2 * np.sum(theta[1:] ** 2)

        x0 = np.r_[0.0, np.full(Q.shape[1], 1.0 / Q.shape[1])]
        bounds = [(None, None)] + [(0.0, None)] * Q.shape[1]
        self.theta = minimize(loss, x0, method="L-BFGS-B", bounds=bounds).x
        return self

    def predict(self, Q):
        return expit(self.theta[0] + logit(np.clip(Q, 1e-6, 1 - 1e-6)) @ self.theta[1:])


class ClinicalOrdinalStack:
    def __init__(self, inner_folds=5, groups=None):
        self.inner_folds = inner_folds
        self.groups = groups          # optional group labels for a grouped inner CV

    def fit(self, X, y):
        Z, y = clinical_features(X), np.asarray(y)
        w = balanced_weights(y)
        if self.groups is not None:
            inner = list(StratifiedGroupKFold(self.inner_folds, shuffle=True, random_state=SEED).split(Z, y, self.groups))
        else:
            inner = list(StratifiedKFold(self.inner_folds, shuffle=True, random_state=SEED).split(Z, y))
        self.models, self.metas = {}, {}
        for k in (1, 2):                               # task k: y >= k
            t = (y >= k).astype(int)
            Q = np.zeros((len(y), 3))
            for a, b in inner:
                for j, make in enumerate(base_learners()):
                    Q[b, j] = make().fit(Z[a], t[a], sample_weight=w[a]).predict_proba(Z[b])[:, 1]
            self.models[k] = [make().fit(Z, t, sample_weight=w) for make in base_learners()]
            self.metas[k] = NonNegLogitStack().fit(Q, t, w)
        self.classes_ = np.array([0, 1, 2])
        return self

    def _p(self, Z, k):
        Q = np.column_stack([m.predict_proba(Z)[:, 1] for m in self.models[k]])
        return self.metas[k].predict(Q)

    def predict_proba(self, X):
        Z = clinical_features(X)
        p1 = self._p(Z, 1)
        p2 = np.minimum(self._p(Z, 2), p1)
        P = np.column_stack([1 - p1, p1 - p2, p2]).clip(1e-9, None)
        return P / P.sum(1, keepdims=True)

    def predict(self, X):
        return self.predict_proba(X).argmax(1)
