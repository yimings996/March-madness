"""
Train and save the March Madness prediction model.
Kept lightweight to avoid memory issues.
"""
import os
import pickle
import pandas as pd
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import GradientBoostingClassifier

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

from features import build_training_data, build_matchup_features

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")


def build_model():
    if HAS_XGB:
        return xgb.XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            eval_metric="logloss", random_state=42,
            n_jobs=2,  # limit parallelism
        )
    return GradientBoostingClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.8, random_state=42,
    )


def train(gender="M"):
    os.makedirs(MODEL_DIR, exist_ok=True)
    model_path = os.path.join(MODEL_DIR, f"{gender}_model.pkl")
    feat_path  = os.path.join(MODEL_DIR, f"{gender}_feature_cols.pkl")

    print(f"\n=== Training {gender} model ===")
    X, y = build_training_data(gender)
    print(f"Training data: {X.shape}, win rate: {y.mean():.3f}")

    X = X.drop(columns=X.columns[X.isnull().mean() > 0.5].tolist())
    X = X.fillna(X.median(numeric_only=True))
    feature_cols = X.columns.tolist()

    clf = build_model()

    print("Cross-validating (3-fold)...")
    scores = cross_val_score(clf, X, y, cv=3, scoring="roc_auc", n_jobs=1)
    print(f"CV AUC: {scores.mean():.4f} ± {scores.std():.4f}")

    print("Training final model...")
    clf.fit(X, y)

    with open(model_path, "wb") as f:
        pickle.dump(clf, f)
    with open(feat_path, "wb") as f:
        pickle.dump(feature_cols, f)
    print(f"Saved: {model_path}")
    return clf, feature_cols


def load_model(gender="M"):
    with open(os.path.join(MODEL_DIR, f"{gender}_model.pkl"), "rb") as f:
        clf = pickle.load(f)
    with open(os.path.join(MODEL_DIR, f"{gender}_feature_cols.pkl"), "rb") as f:
        feature_cols = pickle.load(f)
    return clf, feature_cols


def predict_matchup_prob(clf, feature_cols, team_stats, t1, t2):
    """P(t1 beats t2), averaged over both orderings for symmetry."""
    feat1 = build_matchup_features(team_stats, t1, t2)
    feat2 = build_matchup_features(team_stats, t2, t1)
    if feat1 is None or feat2 is None:
        return 0.5

    def to_df(feat):
        return pd.DataFrame([{c: feat.get(c, 0) for c in feature_cols}])

    p1 = clf.predict_proba(to_df(feat1))[0][1]
    p2 = 1.0 - clf.predict_proba(to_df(feat2))[0][1]
    return (p1 + p2) / 2.0


if __name__ == "__main__":
    for g in ["M", "W"]:
        try:
            train(g)
        except Exception as e:
            import traceback
            print(f"Failed {g}: {e}")
            traceback.print_exc()
