from pathlib import Path
import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (precision_score, recall_score, f1_score, roc_auc_score,
                             average_precision_score, matthews_corrcoef, confusion_matrix)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def detect_columns(df):
    cols = list(df.columns)
    low = {str(c).lower(): c for c in cols}
    def find(keys):
        for key in keys:
            for k, original in low.items():
                if key in k:
                    return original
        return None
    return {
        "id": find(["consumer_id", "customer_id", "client", "meter_id", "user_id"]),
        "label": find(["label", "theft", "target", "class", "fraud", "flag"]),
        "timestamp": find(["timestamp", "datetime", "date", "time"]),
        "consumption": find(["consumption", "energy", "kwh", "reading", "load"])
    }


def _numeric_reading_columns(df, excluded):
    candidates = []
    for c in df.columns:
        if c in excluded:
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            candidates.append(c)
        else:
            converted = pd.to_numeric(df[c], errors="coerce")
            if converted.notna().sum() > 0:
                candidates.append(c)
    return candidates


def _binary_labels(series):
    s = series.copy()
    if pd.api.types.is_numeric_dtype(s):
        vals = sorted(pd.Series(s.dropna().unique()).tolist())
        if len(vals) != 2:
            raise ValueError(f"Target must have exactly 2 classes; found {len(vals)}: {vals[:10]}")
        return (s == vals[-1]).astype(int), {str(vals[0]): 0, str(vals[-1]): 1}
    normalized = s.astype(str).str.strip().str.lower()
    positive = {"1", "yes", "true", "theft", "fraud", "abnormal", "suspicious", "positive"}
    negative = {"0", "no", "false", "normal", "genuine", "negative", "non-theft", "non_theft"}
    unknown = set(normalized.dropna().unique()) - positive - negative
    if unknown:
        raise ValueError("Unrecognized label values: " + ", ".join(sorted(unknown)[:10]) +
                         ". Convert target to 0/1 or normal/theft.")
    return normalized.isin(positive).astype(int), {"negative": 0, "positive": 1}


def build_features(df, label_col, id_col=None, timestamp_col=None, consumption_col=None):
    data = df.copy()
    if label_col not in data:
        raise ValueError("Selected target column does not exist.")
    labels, _ = _binary_labels(data[label_col])
    data["_target"] = labels
    if id_col and id_col in data.columns and consumption_col and consumption_col in data.columns:
        # Long format: aggregate readings into one row per consumer.
        data["_cons"] = pd.to_numeric(data[consumption_col], errors="coerce")
        grouped = data.groupby(id_col, dropna=False)
        feats = grouped["_cons"].agg(["mean", "median", "std", "min", "max", "sum", "count"]).fillna(0)
        feats.columns = ["cons_mean", "cons_median", "cons_std", "cons_min", "cons_max", "cons_sum", "reading_count"]
        feats["cons_cv"] = feats["cons_std"] / feats["cons_mean"].replace(0, np.nan)
        feats["cons_cv"] = feats["cons_cv"].replace([np.inf, -np.inf], np.nan).fillna(0)
        feats["zero_reading_rate"] = grouped["_cons"].apply(lambda x: (x.fillna(0) == 0).mean())
        feats["missing_reading_rate"] = grouped["_cons"].apply(lambda x: x.isna().mean())
        if timestamp_col and timestamp_col in data:
            times = pd.to_datetime(data[timestamp_col], errors="coerce")
            tmp = data.assign(_hour=times.dt.hour, _weekday=times.dt.dayofweek)
            time_features = tmp.groupby(id_col).agg(hour_mean=("_hour", "mean"), weekday_mean=("_weekday", "mean"))
            feats = feats.join(time_features)
        y = data.groupby(id_col)["_target"].agg(lambda x: x.mode().iloc[0] if not x.mode().empty else x.iloc[0])
        out = feats.join(y.rename("target")).reset_index()
        return out.drop(columns=["target"]), out["target"].astype(int), out[id_col].astype(str)
    # Wide format: each consumer is one row; numeric columns are readings/features.
    excluded = {label_col}
    if id_col and id_col in data:
        excluded.add(id_col)
    if timestamp_col and timestamp_col in data:
        excluded.add(timestamp_col)
    cols = _numeric_reading_columns(data, excluded)
    if not cols:
        raise ValueError("No numeric consumption/feature columns found. For long format, select the consumption column.")
    numeric = data[cols].apply(pd.to_numeric, errors="coerce")
    feats = pd.DataFrame(index=data.index)
    feats["reading_mean"] = numeric.mean(axis=1)
    feats["reading_median"] = numeric.median(axis=1)
    feats["reading_std"] = numeric.std(axis=1)
    feats["reading_min"] = numeric.min(axis=1)
    feats["reading_max"] = numeric.max(axis=1)
    feats["reading_sum"] = numeric.sum(axis=1)
    feats["reading_count"] = numeric.notna().sum(axis=1)
    feats["missing_rate"] = numeric.isna().mean(axis=1)
    feats["zero_rate"] = numeric.fillna(0).eq(0).mean(axis=1)
    feats["coefficient_variation"] = (feats["reading_std"] / feats["reading_mean"].replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)
    # Preserve additional numeric columns as possible engineered/input features.
    for c in cols:
        feats[f"source_{c}"] = numeric[c]
    ids = data[id_col].astype(str) if id_col and id_col in data else pd.Series(data.index.astype(str), index=data.index)
    return feats, data["_target"].astype(int), ids


def _safe_auc(metric_fn, y, scores):
    try:
        return float(metric_fn(y, scores))
    except Exception:
        return np.nan


def run_experiment(df, label_col, id_col=None, timestamp_col=None, consumption_col=None, test_size=0.2):
    X, y, ids = build_features(df, label_col, id_col, timestamp_col, consumption_col)
    if y.nunique() != 2:
        raise ValueError("The target must contain both classes.")
    stratify = y if y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test, id_train, id_test = train_test_split(
        X, y, ids, test_size=test_size, random_state=42, stratify=stratify
    )
    models = {
        "Logistic Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42))
        ]),
        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(n_estimators=250, class_weight="balanced",
                                             random_state=42, n_jobs=-1, min_samples_leaf=2))
        ])
    }
    rows, scores = [], {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        prob = model.predict_proba(X_test)[:, 1]
        pred = (prob >= 0.5).astype(int)
        scores[name] = prob
        rows.append({
            "Model": name,
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred, zero_division=0),
            "F1": f1_score(y_test, pred, zero_division=0),
            "PR-AUC": _safe_auc(average_precision_score, y_test, prob),
            "ROC-AUC": _safe_auc(roc_auc_score, y_test, prob),
            "MCC": matthews_corrcoef(y_test, pred),
            "False-positive rate": confusion_matrix(y_test, pred, labels=[0,1])[0,1] /
                                   max(1, (y_test == 0).sum())
        })
        Path("models").mkdir(exist_ok=True)
        joblib.dump({"pipeline": model, "feature_columns": list(X.columns)}, Path("models") / (name.lower().replace(" ", "_") + ".joblib"))

    # Isolation Forest anomaly score: fit only on training features.
    imputer = SimpleImputer(strategy="median")
    Xtr = imputer.fit_transform(X_train)
    Xte = imputer.transform(X_test)
    iso = IsolationForest(n_estimators=250, contamination="auto", random_state=42)
    iso.fit(Xtr)
    raw_anomaly = -iso.score_samples(Xte)
    amin, amax = float(raw_anomaly.min()), float(raw_anomaly.max())
    anomaly = (raw_anomaly - amin) / (amax - amin) if amax > amin else np.zeros_like(raw_anomaly)
    supervised = scores["Random Forest"]
    hybrid = 0.7 * supervised + 0.3 * anomaly
    for name, score in [("Isolation Forest", anomaly), ("Hybrid (0.7 RF + 0.3 IF)", hybrid)]:
        pred = (score >= 0.5).astype(int)
        rows.append({
            "Model": name,
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred, zero_division=0),
            "F1": f1_score(y_test, pred, zero_division=0),
            "PR-AUC": _safe_auc(average_precision_score, y_test, score),
            "ROC-AUC": _safe_auc(roc_auc_score, y_test, score),
            "MCC": matthews_corrcoef(y_test, pred),
            "False-positive rate": confusion_matrix(y_test, pred, labels=[0,1])[0,1] /
                                   max(1, (y_test == 0).sum())
        })
    review = pd.DataFrame({
        "consumer_id": id_test.to_numpy(),
        "actual_label_for_evaluation": y_test.to_numpy(),
        "random_forest_score": supervised,
        "anomaly_score": anomaly,
        "hybrid_risk_score": hybrid
    }).sort_values("hybrid_risk_score", ascending=False)
    review["review_priority"] = np.arange(1, len(review) + 1)
    Path("results").mkdir(exist_ok=True)
    review.to_csv("results/ranked_review_list.csv", index=False)
    metrics = pd.DataFrame(rows)
    metrics.to_csv("results/model_metrics.csv", index=False)
    return {
        "metrics": metrics,
        "review": review,
        "n_test": len(y_test),
        "positive_test": int(y_test.sum())
    }
