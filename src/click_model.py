import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# logistic reg on the input cols
def make_model(cols):

    # item, position and user features are categories
    cat = [c for c in cols if c != "affinity_shown"]
    parts = [("cat", OneHotEncoder(handle_unknown="ignore"), cat)]
    if "affinity_shown" in cols:
        parts.append(("num", StandardScaler(), ["affinity_shown"]))
    return Pipeline([("prep", ColumnTransformer(parts)), ("lr", LogisticRegression(max_iter=300))])

def select_features(d, feature_sets, n_folds=5):

    y = d["click"].to_numpy()
    folds = list(StratifiedKFold(n_folds, shuffle=True, random_state=0).split(d, y))

    rows = []
    for name, cols in feature_sets.items():
        X = d[cols].copy()

        for c in cols:
            if c != "affinity_shown":
                X[c] = X[c].astype(str)

        losses, aucs = [], []
        for tr, te in folds:
            p = make_model(cols).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
            losses.append(log_loss(y[te], p))
            aucs.append(roc_auc_score(y[te], p))

        rows.append({"features": name, "n_inputs": len(cols), "log_loss": np.mean(losses), "log_loss_se": np.std(losses, ddof=1) / np.sqrt(n_folds), "auc": np.mean(aucs)})

    cv = pd.DataFrame(rows)

    # a model that always predicts the average click rate
    const = log_loss(y, np.full(len(y), y.mean()))
    cv["gain_vs_constant_%"] = 100 * (const - cv["log_loss"]) / const
    best = cv.loc[cv["log_loss"].idxmin()]

    # 1-standard-error rule
    within = cv[cv["log_loss"] <= best["log_loss"] + best["log_loss_se"]]
    chosen = within.sort_values("n_inputs").iloc[0]["features"]
    cv["chosen"] = cv["features"] == chosen
    print(cv.round(5).to_string(index=False))
    print("\nSelected (simplest within 1 SE of the best):", chosen)

    return cv, chosen

        
