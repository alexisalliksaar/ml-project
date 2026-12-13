"""Shared loading, preprocessing, cross-validation, and model saving.

"""

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from tqdm.auto import tqdm

# Preprocessor steps emit ndarrays; boosters still warn when predicting without names.
warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names",
    category=UserWarning,
    module="sklearn.utils.validation",
)

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL_DIR = ROOT / "saved_data" / "original"
FEATURES_DIR = ROOT / "saved_data" / "features"
MODELS_DIR = ROOT / "saved_models"
SUBMISSIONS_DIR = ROOT / "submissions"
FIGURES_DIR = ROOT / "figures"
SCORES_PATH = MODELS_DIR / "SCORES.md"
DECISIONS_PATH = MODELS_DIR / "decisions.json"
COMPARISON_PATH = FEATURES_DIR / "comparison.json"
SELECTION_PATH = MODELS_DIR / "selection.json"

TARGET = "addicted_label"
CV_SEED = 22
CV_SPLITS = 5

# Frozen probe used to compare feature sets and samplers. Same defaults as
# the original train_xgboost
FROZEN_XGB = dict(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
)

_DEVICE_CACHE: dict[str, str] | None = None


def load_raw() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the local competition CSVs. The id column is the index."""
    train = pd.read_csv(ORIGINAL_DIR / "train.csv", index_col="id")
    test = pd.read_csv(ORIGINAL_DIR / "test.csv", index_col="id")
    return train, test


def load_sample_submission() -> pd.DataFrame:
    return pd.read_csv(ORIGINAL_DIR / "sample_submission.csv")


def split_xy(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    y = frame[TARGET]
    x = frame.drop(columns=[TARGET])
    return x, y


def add_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply feature engineering to a dataframe."""
    d = frame.copy()
    d["social_share"] = d.social_media_hours / d.daily_screen_time_hours
    d["gaming_share"] = d.gaming_hours / d.daily_screen_time_hours
    d["work_share"] = d.work_study_hours / d.daily_screen_time_hours
    d["other_screen"] = (
        d.daily_screen_time_hours
        - d.social_media_hours
        - d.gaming_hours
        - d.work_study_hours
    )
    d["weekend_diff"] = d.weekend_screen_time - d.daily_screen_time_hours
    d["screen_vs_sleep"] = d.daily_screen_time_hours / d.sleep_hours
    d["opens_per_notif"] = d.app_opens_per_day / d.notifications_per_day
    d["social_plus_gaming"] = d.social_media_hours + d.gaming_hours
    d["leisure_share"] = (
        d.social_media_hours + d.gaming_hours
    ) / d.daily_screen_time_hours
    d["free_hours"] = 24 - d.sleep_hours - d.work_study_hours
    d["screen_per_open"] = d.daily_screen_time_hours / d.app_opens_per_day
    stress_map = {"Low": 0, "Medium": 1, "High": 2}
    d["stress_num"] = d.stress_level.map(stress_map)
    d["age_stress"] = d.age * d.stress_num
    return d.replace([np.inf, -np.inf], np.nan)


def save_features(train_fe: pd.DataFrame, test_fe: pd.DataFrame) -> None:
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    train_fe.to_csv(FEATURES_DIR / "train.csv")
    test_fe.to_csv(FEATURES_DIR / "test.csv")


def load_modeling_frame() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Load the feature file when notebook 2 marked it as better, else raw."""
    if COMPARISON_PATH.exists():
        meta = json.loads(COMPARISON_PATH.read_text(encoding="utf-8"))
        if meta.get("use_features"):
            train = pd.read_csv(FEATURES_DIR / "train.csv", index_col="id")
            test = pd.read_csv(FEATURES_DIR / "test.csv", index_col="id")
            return train, test, meta
        return (*load_raw(), meta)
    return (*load_raw(), {"use_features": False})


def make_preprocessor(x: pd.DataFrame) -> ColumnTransformer:
    numerical_cols = x.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = [c for c in x.columns if c not in numerical_cols]
    numerical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numerical_transformer, numerical_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )


def _to_dense(x):
    if hasattr(x, "toarray"):
        return x.toarray()
    return np.asarray(x)


def dense_preprocessor(preprocessor) -> Pipeline:
    """CatBoost GPU and AdaBoost need a dense matrix. One-hot output is sparse."""
    return Pipeline(
        [
            ("preprocessor", preprocessor),
            ("to_dense", FunctionTransformer(_to_dense, accept_sparse=True)),
        ]
    )


def make_pca_preprocessor(preprocessor, variance=0.95) -> Pipeline:
    """Preprocessor, densify, then PCA (used only when comparing to a non-PCA path)."""
    return Pipeline(
        [
            ("preprocessor", clone(preprocessor)),
            ("to_dense", FunctionTransformer(_to_dense, accept_sparse=True)),
            ("pca", PCA(n_components=variance, random_state=42)),
        ]
    )


def boost_device() -> dict[str, str]:
    """Probe each booster once. A missing GPU becomes 'cpu' and is cached.

    Returns keys xgboost, lightgbm, catboost with values 'gpu' or 'cpu'.
    """
    global _DEVICE_CACHE
    if _DEVICE_CACHE is not None:
        return _DEVICE_CACHE

    x_probe = np.array([[0.0], [1.0], [0.0], [1.0]], dtype=float)
    y_probe = np.array([0, 1, 0, 1])
    found: dict[str, str] = {}

    try:
        from xgboost import XGBClassifier

        probe = XGBClassifier(
            n_estimators=1,
            max_depth=1,
            tree_method="hist",
            device="cuda",
            verbosity=0,
        )
        probe.fit(x_probe, y_probe)
        # XGBoost keeps going on CPU when CUDA is missing, and records that
        # choice on the booster. A warning-free fit is not proof of a GPU.
        config = json.loads(probe.get_booster().save_config())
        device = config["learner"]["generic_param"].get("device", "cpu")
        found["xgboost"] = "gpu" if device == "cuda" else "cpu"
    except Exception:
        found["xgboost"] = "cpu"

    try:
        from lightgbm import LGBMClassifier

        LGBMClassifier(
            n_estimators=1,
            num_leaves=2,
            device_type="gpu",
            verbosity=-1,
        ).fit(x_probe, y_probe)
        found["lightgbm"] = "gpu"
    except Exception:
        found["lightgbm"] = "cpu"

    try:
        from catboost import CatBoostClassifier

        CatBoostClassifier(
            iterations=1,
            depth=1,
            task_type="GPU",
            devices="0",
            verbose=False,
            allow_writing_files=False,
        ).fit(x_probe, y_probe)
        found["catboost"] = "gpu"
    except Exception:
        found["catboost"] = "cpu"

    _DEVICE_CACHE = found
    print(
        "Booster devices: "
        + ", ".join(f"{name}={device}" for name, device in found.items())
    )
    return found


def _fit_with_fallback(library: str, build, x_train, y_train):
    """Fit on the probed device. If that fit raises, cache CPU and fit again."""
    boost_device()
    device = _DEVICE_CACHE[library]
    model = build(device)
    try:
        model.fit(x_train, y_train)
        return model
    except Exception as exc:
        if device == "cpu":
            raise
        print(f"{library} GPU fit failed ({exc}). Continuing on CPU.")
        _DEVICE_CACHE[library] = "cpu"
        model = build("cpu")
        model.fit(x_train, y_train)
        return model


def train_decision_tree(
    x_train,
    y_train,
    preprocessor,
    max_depth=None,
    min_samples_leaf=1,
    max_features=None,
    class_weight=None,
    random_state=CV_SEED,
):
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                DecisionTreeClassifier(
                    max_depth=max_depth,
                    min_samples_leaf=min_samples_leaf,
                    max_features=max_features,
                    class_weight=class_weight,
                    random_state=random_state,
                ),
            ),
        ]
    )
    model.fit(x_train, y_train)
    return model


def train_random_forest(
    x_train,
    y_train,
    preprocessor,
    n_estimators=100,
    max_depth=None,
    min_samples_leaf=1,
    max_features="sqrt",
    class_weight=None,
    random_state=CV_SEED,
    chunk=10,
):
    pre = clone(preprocessor)
    xt = pre.fit_transform(x_train)
    rf = RandomForestClassifier(
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        class_weight=class_weight,
        n_jobs=-1,
        random_state=random_state,
        warm_start=True,
    )
    steps = list(range(chunk, n_estimators, chunk)) + [n_estimators]
    for n in tqdm(steps, desc="Random Forest (trees)"):
        rf.set_params(n_estimators=n)
        rf.fit(xt, y_train)
    return Pipeline([("preprocessor", pre), ("classifier", rf)])


def train_logistic_regression(
    x_train,
    y_train,
    preprocessor,
    C=1.0,
    penalty="l2",
    class_weight=None,
    max_iter=2000,
    random_state=CV_SEED,
):
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                LogisticRegression(
                    C=C,
                    penalty=penalty,
                    class_weight=class_weight,
                    max_iter=max_iter,
                    random_state=random_state,
                ),
            ),
        ]
    )
    model.fit(x_train, y_train)
    return model


def train_xgboost(
    x_train,
    y_train,
    preprocessor,
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=1,
    reg_lambda=1.0,
    gamma=0.0,
    scale_pos_weight=1.0,
    random_state=CV_SEED,
):
    from xgboost import XGBClassifier

    def build(device):
        xgb_device = "cuda" if device == "gpu" else "cpu"
        return Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "classifier",
                    XGBClassifier(
                        n_estimators=n_estimators,
                        max_depth=max_depth,
                        learning_rate=learning_rate,
                        subsample=subsample,
                        colsample_bytree=colsample_bytree,
                        min_child_weight=min_child_weight,
                        reg_lambda=reg_lambda,
                        gamma=gamma,
                        scale_pos_weight=scale_pos_weight,
                        tree_method="hist",
                        device=xgb_device,
                        eval_metric="auc",
                        random_state=random_state,
                    ),
                ),
            ]
        )

    return _fit_with_fallback("xgboost", build, x_train, y_train)


def train_lightgbm(
    x_train,
    y_train,
    preprocessor,
    n_estimators=200,
    learning_rate=0.1,
    num_leaves=31,
    max_depth=-1,
    min_child_samples=20,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    random_state=CV_SEED,
):
    from lightgbm import LGBMClassifier

    def build(device):
        return Pipeline(
            [
                ("preprocessor", preprocessor),
                (
                    "classifier",
                    LGBMClassifier(
                        n_estimators=n_estimators,
                        learning_rate=learning_rate,
                        num_leaves=num_leaves,
                        max_depth=max_depth,
                        min_child_samples=min_child_samples,
                        subsample=subsample,
                        subsample_freq=1,
                        colsample_bytree=colsample_bytree,
                        reg_lambda=reg_lambda,
                        objective="binary",
                        device_type=device,
                        n_jobs=-1,
                        random_state=random_state,
                        verbosity=-1,
                        force_row_wise=True,
                    ),
                ),
            ]
        )

    return _fit_with_fallback("lightgbm", build, x_train, y_train)


def train_catboost(
    x_train,
    y_train,
    preprocessor,
    n_estimators=100,
    learning_rate=0.1,
    depth=6,
    l2_leaf_reg=3.0,
    random_strength=1.0,
    subsample=0.8,
    random_state=CV_SEED,
):
    from catboost import CatBoostClassifier

    def build(device):
        task_type = "GPU" if device == "gpu" else "CPU"
        params = dict(
            iterations=n_estimators,
            learning_rate=learning_rate,
            depth=depth,
            l2_leaf_reg=l2_leaf_reg,
            random_strength=random_strength,
            loss_function="Logloss",
            eval_metric="AUC",
            task_type=task_type,
            random_seed=random_state,
            verbose=False,
            allow_writing_files=False,
        )
        if task_type == "GPU":
            params["devices"] = "0"
        if subsample < 1:
            params["bootstrap_type"] = "Bernoulli"
            params["subsample"] = subsample
        return Pipeline(
            [
                ("preprocessor", dense_preprocessor(preprocessor)),
                ("classifier", CatBoostClassifier(**params)),
            ]
        )

    return _fit_with_fallback("catboost", build, x_train, y_train)


def train_adaboost(
    x_train,
    y_train,
    preprocessor,
    n_estimators=80,
    learning_rate=0.5,
    max_depth=2,
    random_state=CV_SEED,
):
    model = Pipeline(
        [
            ("preprocessor", dense_preprocessor(preprocessor)),
            (
                "classifier",
                AdaBoostClassifier(
                    estimator=DecisionTreeClassifier(
                        max_depth=max_depth, random_state=random_state
                    ),
                    n_estimators=n_estimators,
                    learning_rate=learning_rate,
                    random_state=random_state,
                ),
            ),
        ]
    )
    model.fit(x_train, y_train)
    return model


def cv_auc(train_fn, x, y, preprocessor, n_splits=CV_SPLITS, random_state=CV_SEED, **params):
    """5-fold stratified ROC AUC. Also returns out-of-fold probabilities."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    scores = []
    oof = np.zeros(len(y), dtype=float)
    for tr_idx, val_idx in tqdm(skf.split(x, y), total=n_splits, desc="CV folds"):
        model = train_fn(x.iloc[tr_idx], y.iloc[tr_idx], clone(preprocessor), **params)
        proba = model.predict_proba(x.iloc[val_idx])[:, 1]
        oof[val_idx] = proba
        scores.append(float(roc_auc_score(y.iloc[val_idx], proba)))
    return float(np.mean(scores)), float(np.std(scores)), scores, oof


def rel_path(path: Path | str) -> str:
    """Project-root-relative path for logs (forward slashes)."""
    p = Path(path)
    try:
        return p.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def _rel(path: Path) -> str:
    return rel_path(path)


def _prediction_frame(ids, proba) -> pd.DataFrame:
    return pd.DataFrame({"id": np.asarray(ids), TARGET: proba})


def save_run(
    name: str,
    notebook: str,
    model,
    out_dir: Path,
    train_ids,
    oof,
    test_ids,
    test_proba,
    mean_auc: float,
    std_auc: float,
    device: str,
    params: dict | None = None,
    *,
    write_oof: bool = False,
) -> dict:
    """Write the model, test CSV, metrics JSON, and refresh SCORES.md.

    OOF probabilities are optional on disk (``write_oof=False`` by default).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    model_path = out_dir / f"{name}.joblib"
    joblib.dump(model, model_path)
    if write_oof and oof is not None:
        _prediction_frame(train_ids, oof).to_csv(out_dir / f"{name}_oof.csv", index=False)
    _prediction_frame(test_ids, test_proba).to_csv(
        SUBMISSIONS_DIR / f"{name}.csv", index=False
    )
    meta = {
        "notebook": notebook,
        "model": name,
        "mean_auc": mean_auc,
        "std_auc": std_auc,
        "device": device,
        "path": _rel(model_path),
        "params": params or {},
    }
    (out_dir / f"{name}_metrics.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    rewrite_scores()
    return meta


def record_decision(section: str, body: str) -> None:
    """Store a short dataset-choice note and refresh the score log."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    decisions = {}
    if DECISIONS_PATH.exists():
        decisions = json.loads(DECISIONS_PATH.read_text(encoding="utf-8"))
    decisions[section] = body.strip() + "\n"
    DECISIONS_PATH.write_text(json.dumps(decisions, indent=2), encoding="utf-8")
    rewrite_scores()


def write_selection(kind: str, name: str, path: str, mean_auc: float, std_auc: float) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "kind": kind,
        "name": name,
        "path": path,
        "mean_auc": mean_auc,
        "std_auc": std_auc,
    }
    SELECTION_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _score_row(row: dict, *, show_notebook: bool) -> str:
    if show_notebook:
        return "| {notebook} | {model} | {mean_auc:.6f} | {std_auc:.6f} | {device} | `{path}` |".format(
            **row
        )
    return "| {model} | {mean_auc:.6f} | {std_auc:.6f} | {device} | `{path}` |".format(**row)


def _append_score_table(
    lines: list[str],
    rows: list[dict],
    *,
    show_notebook: bool,
) -> None:
    if not rows:
        return
    if show_notebook:
        lines.extend(
            [
                "| Notebook | Model | Mean AUC | Std AUC | Device | Path |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
        )
    else:
        lines.extend(
            [
                "| Model | Mean AUC | Std AUC | Device | Path |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
    for row in rows:
        lines.append(_score_row(row, show_notebook=show_notebook))
    lines.append("")


def rewrite_scores() -> None:
    """Rebuild SCORES.md from metrics JSON files so a re-run replaces its row."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for metrics_path in sorted(MODELS_DIR.glob("*/*_metrics.json")):
        meta = json.loads(metrics_path.read_text(encoding="utf-8"))
        rows.append(meta)

    by_nb: dict[str, list[dict]] = {}
    for row in rows:
        by_nb.setdefault(str(row["notebook"]), []).append(row)
    for nb_rows in by_nb.values():
        nb_rows.sort(key=lambda r: (-float(r["mean_auc"]), r["model"]))

    lines = [
        "# Saved model scores",
        "",
        "5-fold ROC AUC on the training rows. Re-running a saved model replaces its row.",
        "Prediction CSVs live in `submissions/` and are not uploaded anywhere.",
        "",
    ]

    section_titles = {
        "04": "## Notebook 04 — family screens",
        "05": "## Notebook 05 — Optuna (top trials saved)",
        "06": "## Notebook 06 — ensemble",
    }
    for notebook in sorted(by_nb):
        title = section_titles.get(notebook, f"## Notebook {notebook}")
        lines.append(title)
        lines.append("")
        _append_score_table(lines, by_nb[notebook], show_notebook=notebook != "05")

    if not rows:
        lines.append("_No saved models yet._")
        lines.append("")
    lines.append("## Decisions")
    lines.append("")
    decisions = {}
    if DECISIONS_PATH.exists():
        decisions = json.loads(DECISIONS_PATH.read_text(encoding="utf-8"))
    if not decisions:
        lines.append("No dataset decisions recorded yet.")
    else:
        for section, body in decisions.items():
            lines.append(f"### {section}")
            lines.append("")
            lines.append(body.rstrip())
            lines.append("")
    SCORES_PATH.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def positive_proba(model, x) -> np.ndarray:
    return model.predict_proba(x)[:, 1]


def eval_auc(model, x_val, y_val) -> float:
    return float(roc_auc_score(y_val, positive_proba(model, x_val)))
