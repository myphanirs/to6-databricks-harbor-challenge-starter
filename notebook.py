# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# dependencies = [
#   "shap==0.49.1",
# ]
# ///
# MAGIC %md
# MAGIC # The Harbor group's list
# MAGIC Follow CHALLENGE.md. These headings are a starting point; implement and check each stage yourself.
# MAGIC
# MAGIC Use the assigned serverless Python 3.12 environment. It supplies Spark, MLflow and scikit-learn.
# MAGIC Check the runtime, install SHAP, then restart Python before setup.

# COMMAND ----------

import sys

if sys.version_info[:2] != (3, 12):
    raise RuntimeError(f"Select the assigned serverless Python 3.12 environment, then rerun. Current: {sys.version}")

# COMMAND ----------

# MAGIC %pip install shap==0.49.1

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# Given browser setup
import hashlib
from pathlib import Path

INPUT_SCHEMA = "training.to6_challenge4_inputs"
CLOSED_TABLE = f"{INPUT_SCHEMA}.closed_returns"
NEW_TABLE = f"{INPUT_SCHEMA}.new_returns"
workspace_user = spark.sql("SELECT current_user() AS username").first()["username"]
EXPERIMENT = f"/Users/{workspace_user}/week-04-challenge"  # your MLflow experiment for this task
OUTPUT_SCHEMA = "training.to6_c4_" + hashlib.sha256(workspace_user.encode("utf-8")).hexdigest()[:12]  # if you save tables
# This notebook's own folder, found when the cell runs: no path is typed into this file, so none is pushed.
_notebook_path = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
TASK_ROOT = Path("/Workspace" + _notebook_path).parent
OUTPUTS = TASK_ROOT / "outputs"  # your exports go here
print({"closed": CLOSED_TABLE, "new": NEW_TABLE, "output_schema": OUTPUT_SCHEMA,
       "outputs": "outputs/ beside this notebook"})

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Know the group's result
# MAGIC See CHALLENGE.md, outcome 1, and rule 4.

# COMMAND ----------

# DBTITLE 1,Pin inputs, count the label, set the baseline
# 1. Know the group's result
import numpy as np
import pandas as pd

# Inputs come only from the group's read-only schema.
assert INPUT_SCHEMA == "training.to6_challenge4_inputs"
assert CLOSED_TABLE == "training.to6_challenge4_inputs.closed_returns"
assert NEW_TABLE == "training.to6_challenge4_inputs.new_returns"

# Pin fixed input versions (Delta time travel) so a replay reads the same rows.
CLOSED_VERSION = 34
NEW_VERSION = 13
closed = (spark.read.option("versionAsOf", CLOSED_VERSION).table(CLOSED_TABLE)
          .toPandas().sort_values("return_id").reset_index(drop=True))
new = (spark.read.option("versionAsOf", NEW_VERSION).table(NEW_TABLE)
       .toPandas().sort_values("return_id").reset_index(drop=True))
assert closed["return_id"].is_unique and new["return_id"].is_unique
print({"closed_rows": len(closed), "new_rows": len(new), "new_tax_years": sorted(new["tax_year"].unique())})

# The label: a closed examination's recorded result. Empty = examination not closed = neither outcome (rule 4).
label_counts = (closed.assign(exam_result=closed["exam_result"].fillna("<empty: not closed>"))
                .groupby(["tax_year", "exam_result"]).size().unstack(fill_value=0))
label_counts["total"] = label_counts.sum(axis=1)
display(label_counts.reset_index())

eligible = closed[closed["exam_result"].isin(["change", "no change"])].copy()
eligible["y"] = (eligible["exam_result"] == "change").astype(int)
train = eligible[eligible["tax_year"].between(2020, 2022)].reset_index(drop=True)
holdout = eligible[eligible["tax_year"] == 2023].reset_index(drop=True)

# Baseline: majority class learned on 2020-2022 only, accuracy measured on 2023 (rule 5).
majority_class = int(train["y"].mode()[0])
baseline_accuracy = float((holdout["y"] == majority_class).mean())
baseline_check = pd.DataFrame([
    {"step": "learn majority class", "tax_years": "2020-2022", "eligible_rows": len(train),
     "change": int(train["y"].sum()), "no_change": int((1 - train["y"]).sum()),
     "result": "change" if majority_class else "no change"},
    {"step": "measure baseline accuracy", "tax_years": "2023", "eligible_rows": len(holdout),
     "change": int(holdout["y"].sum()), "no_change": int((1 - holdout["y"]).sum()),
     "result": f"{baseline_accuracy:.4f}"},
])
display(baseline_check)
print(f"Every candidate must beat accuracy {baseline_accuracy:.4f} on the 2023 closed returns.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Choose what the model may learn from
# MAGIC See CHALLENGE.md, outcome 2, and rules 1 to 3.

# COMMAND ----------

# DBTITLE 1,Build features known at scoring time
# 2. Choose what the model may learn from
# Every kept feature comes from the filed Form 1040 or from filing records that exist before
# this year's return is filed, so it is known when a new return is scored (rule 1).
# Left out: return_id (row key), tax_year (split key; 2024 lies outside the training years),
# filer_zip (identifies where the filer lives, rule 2), synthetic_group (rule 3),
# posted_adjustment_amt (written by the case system on the day a case closes: leaks the result),
# exam_result / y (the label).

FEATURE_DEFENCE = pd.DataFrame([
    ("wages_amt", "wages_amt", "size of reported wage income", "Form 1040 body, when filed"),
    ("wages_prior_year_amt", "wages_prior_year_amt", "previous level of wages, for comparison", "previous year's Form 1040, before this return"),
    ("wages_change_pct", "wages_amt, wages_prior_year_amt", "a sharp year-on-year drop or jump in wages", "both filed by the time this return is filed"),
    ("agi_amt", "agi_amt", "overall income level", "Form 1040 body, when filed"),
    ("non_wage_income_amt", "agi_amt, wages_amt", "income beyond wages (AGI minus wages)", "Form 1040 body, when filed"),
    ("deduction_amt", "deduction_amt", "size of the claimed deduction", "Form 1040 body, when filed"),
    ("deduction_share_of_agi", "deduction_amt, agi_amt", "deduction that is large for the income", "Form 1040 body, when filed"),
    ("total_tax_amt", "total_tax_amt", "tax reported", "Form 1040 body, when filed"),
    ("withholding_amt", "withholding_amt", "tax withheld; missing filled with the 2020-2022 median", "Form 1040 body, when filed"),
    ("withholding_missing", "withholding_amt", "1 where the extract holds no amount; keeps missing apart from a true 0", "Form 1040 body, when filed"),
    ("withholding_minus_tax_amt", "withholding_amt, total_tax_amt", "size of the refund or balance due (0 where withholding is missing)", "Form 1040 body, when filed"),
    ("prior_year_amended", "prior_year_amended", "filer amended the previous year's return", "filing records, before this return is filed"),
], columns=["feature", "source_field", "reason", "timing"])
FEATURES = FEATURE_DEFENCE["feature"].tolist()
EXCLUDED = ["return_id", "tax_year", "filer_zip", "synthetic_group", "posted_adjustment_amt", "exam_result"]

# The only value fitted to data: the fill for an empty withholding amount, learned on 2020-2022 only (rule 5).
WITHHOLDING_FILL = float(train["withholding_amt"].median())


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Feature table indexed by return_id; uses only fields known when a return is scored."""
    missing = df["withholding_amt"].isna()
    withholding = df["withholding_amt"].fillna(WITHHOLDING_FILL)
    X = pd.DataFrame(index=df["return_id"].values)
    X.index.name = "return_id"
    X["wages_amt"] = df["wages_amt"].values.astype(float)
    X["wages_prior_year_amt"] = df["wages_prior_year_amt"].values.astype(float)
    X["wages_change_pct"] = ((df["wages_amt"] - df["wages_prior_year_amt"]) / df["wages_prior_year_amt"]).values
    X["agi_amt"] = df["agi_amt"].values.astype(float)
    X["non_wage_income_amt"] = (df["agi_amt"] - df["wages_amt"]).values.astype(float)
    X["deduction_amt"] = df["deduction_amt"].values.astype(float)
    X["deduction_share_of_agi"] = (df["deduction_amt"] / df["agi_amt"]).values
    X["total_tax_amt"] = df["total_tax_amt"].values.astype(float)
    X["withholding_amt"] = withholding.values
    X["withholding_missing"] = missing.astype(int).values
    X["withholding_minus_tax_amt"] = np.where(missing, 0.0, df["withholding_amt"] - df["total_tax_amt"])
    X["prior_year_amended"] = df["prior_year_amended"].values.astype(int)
    return X[FEATURES]


X_train, y_train = build_features(train), train["y"].to_numpy()
X_holdout, y_holdout = build_features(holdout), holdout["y"].to_numpy()
X_2024 = build_features(new)

# Checks: no excluded column, no empty value, same columns everywhere, missing vs zero kept apart.
assert not set(EXCLUDED) & set(FEATURES)
for name, X in [("train", X_train), ("holdout", X_holdout), ("2024", X_2024)]:
    assert X.columns.equals(X_train.columns) and not X.isna().any().any() and np.isfinite(X.to_numpy()).all(), name
assert X_train["withholding_missing"].sum() == train["withholding_amt"].isna().sum()
assert ((X_train["withholding_missing"] == 0) & (X_train["withholding_amt"] == 0)).sum() == (train["withholding_amt"] == 0).sum()

display(FEATURE_DEFENCE)
print("Left out:", ", ".join(EXCLUDED))
print(f"Empty withholding filled with the 2020-2022 median {WITHHOLDING_FILL:,.0f}; flagged by withholding_missing.")
missing_vs_zero = pd.DataFrame({
    split: {"withholding empty": int(X["withholding_missing"].sum()),
            "withholding true 0": int(((X["withholding_missing"] == 0) & (X["withholding_amt"] == 0)).sum()),
            "rows": len(X)}
    for split, X in [("train 2020-22", X_train), ("holdout 2023", X_holdout), ("new 2024", X_2024)]})
display(missing_vs_zero.reset_index(names="count"))
print("Change rate in training, withholding empty vs present:",
      train.groupby(train["withholding_amt"].isna())["y"].mean().round(3).to_dict())

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Train and record two candidates
# MAGIC See CHALLENGE.md, outcome 3, and rules 5 and 6.
# MAGIC Record each candidate as its own run in `EXPERIMENT`. Call the helper below after logging both final runs' metrics.

# COMMAND ----------

# DBTITLE 1,Train and record two candidates
# 3. Train and record two candidates
# Both learn only from 2020-2022 (X_train); settings are chosen by cross-validation inside 2020-2022,
# so the 2023 returns never fit any step (rule 5). Each candidate is its own MLflow run (rule 6).
import mlflow
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42
CAPACITY_PER_100 = 4
mlflow.sklearn.autolog(disable=True)  # log only what is written below
mlflow.set_experiment(EXPERIMENT)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def capacity_flags(scores, return_ids, per_100=CAPACITY_PER_100):
    """Flag the top `per_100` per 100 scored returns. Tie rule: higher score first, then lower return_id.
    Returns flags (0/1, in input order), the capacity size and the capacity-score cutoff."""
    scores, return_ids = np.asarray(scores, dtype=float), np.asarray(return_ids)
    n_cap = len(scores) * per_100 // 100
    order = np.lexsort((return_ids, -scores))  # last key is primary: -score, then return_id
    flags = np.zeros(len(scores), dtype=int)
    flags[order[:n_cap]] = 1
    cutoff = float(scores[order[n_cap - 1]])
    return flags, n_cap, cutoff


def holdout_metrics(scores, flags, y):
    tn, fp, fn, tp = confusion_matrix(y, flags, labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "accuracy": (tp + tn) / len(y),
            "roc_auc": roc_auc_score(y, scores),
            "average_precision": average_precision_score(y, scores),
            "baseline_accuracy": baseline_accuracy}


candidates = {
    "logistic_regression": GridSearchCV(
        Pipeline([("scale", StandardScaler()),
                  ("model", LogisticRegression(max_iter=2000, random_state=SEED))]),
        {"model__C": [0.01, 0.1, 1.0, 10.0]}, scoring="average_precision", cv=cv),
    "decision_tree": GridSearchCV(
        DecisionTreeClassifier(random_state=SEED),
        {"max_depth": [2, 3, 4, 5, 6], "min_samples_leaf": [10, 25, 50]},
        scoring="average_precision", cv=cv),
}

fitted, holdout_scores, run_ids, results = {}, {}, {}, []
for run_name, search in candidates.items():
    search.fit(X_train, y_train)
    model = search.best_estimator_
    scores = model.predict_proba(X_holdout[X_train.columns])[:, list(model.classes_).index(1)]
    flags, n_cap, cutoff = capacity_flags(scores, X_holdout.index)
    metrics = holdout_metrics(scores, flags, y_holdout)
    metrics.update({"cv_average_precision": float(search.best_score_), "capacity_cutoff_score": cutoff,
                    "n_flagged": int(flags.sum()), "n_scored": len(scores)})
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params({"model_type": type(model[-1] if hasattr(model, "steps") else model).__name__,
                           **{k.replace("model__", ""): v for k, v in search.best_params_.items()},
                           "features": ",".join(FEATURES), "withholding_fill": WITHHOLDING_FILL,
                           "train_split": "tax_year 2020-2022 closed results",
                           "eval_split": "tax_year 2023 closed results",
                           "tuning": "5-fold stratified CV on train, seed 42",
                           "measure": "average_precision (tuning); confusion counts at capacity flags (2023)",
                           "flag_rule": "top 4 per 100 scored; ties: lower return_id first",
                           "input_versions": f"closed v{CLOSED_VERSION}, new v{NEW_VERSION}",
                           "sklearn_version": sklearn.__version__})
        mlflow.log_metrics(metrics)
    fitted[run_name], holdout_scores[run_name], run_ids[run_name] = model, scores, run.info.run_id
    results.append({"run_name": run_name, "run_id": run.info.run_id, **search.best_params_, **metrics})

# Compare the two candidates from what the runs recorded, beside the accuracy they must beat.
recorded = pd.DataFrame([{"run_name": r.data.tags["mlflow.runName"], "run_id": rid, **r.data.metrics}
                         for rid in run_ids.values() for r in [mlflow.get_run(rid)]])
display(recorded[["run_name", "run_id", "baseline_accuracy", "accuracy", "roc_auc", "average_precision",
                  "cv_average_precision", "tp", "fp", "fn", "tn", "precision", "recall",
                  "capacity_cutoff_score", "n_flagged", "n_scored"]])
print({k: v.best_params_ for k, v in candidates.items()})

# COMMAND ----------

# Given: export just this execution's two MLflow runs. Call after both are finished.
import mlflow
import pandas as pd


def export_candidate_runs(first_run_id, second_run_id):
    experiment = mlflow.get_experiment_by_name(EXPERIMENT)
    if experiment is None or first_run_id == second_run_id:
        raise ValueError("Use two distinct finished runs from this experiment.")
    rows = []
    for run_id in (first_run_id, second_run_id):
        run = mlflow.get_run(run_id)
        if run.info.status != "FINISHED" or run.info.experiment_id != experiment.experiment_id:
            raise ValueError("A candidate run is unfinished or belongs to another experiment.")
        row = {"run_id": run_id, "run_name": run.data.tags.get("mlflow.runName")}
        row.update({f"params.{k}": v for k, v in run.data.params.items()})
        row.update({f"metrics.{k}": v for k, v in run.data.metrics.items()})
        rows.append(row)
    OUTPUTS.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUTPUTS / "runs.csv", index=False)

# COMMAND ----------

# DBTITLE 1,Export this execution's two runs
# Export the two runs from this execution to outputs/runs.csv and read it back.
export_candidate_runs(run_ids["logistic_regression"], run_ids["decision_tree"])
runs_csv = pd.read_csv(OUTPUTS / "runs.csv")
assert set(runs_csv["run_id"]) == set(run_ids.values())
assert {f"metrics.{m}" for m in ["tn", "fp", "fn", "tp", "precision", "recall"]} <= set(runs_csv.columns)
display(runs_csv)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Set the group's list
# MAGIC See CHALLENGE.md, outcome 4, and rule 7.

# COMMAND ----------

# DBTITLE 1,2023 error trade-off and capacity checks
# 4. Set the group's list: evidence for the decision (no files written here).
# Rule 7: capacity = 4 per 100 scored. A stricter list (fewer per 100) is shown for comparison only.
HOURS_PER_NO_CHANGE_EXAM = 6


def top_k_flags(scores, return_ids, n):
    """Flag the n highest scores. Tie rule: higher score first, then lower return_id."""
    order = np.lexsort((np.asarray(return_ids), -np.asarray(scores, dtype=float)))
    flags = np.zeros(len(scores), dtype=int)
    flags[order[:n]] = 1
    return flags


# Errors of both kinds on the 2023 closed returns, at the capacity list and at stricter lists.
tradeoff = []
for run_name, scores in holdout_scores.items():
    for per_100 in [1, 2, 3, 4]:
        n = len(scores) * per_100 // 100
        flags = top_k_flags(scores, X_holdout.index, n)
        tn, fp, fn, tp = confusion_matrix(y_holdout, flags, labels=[0, 1]).ravel()
        tradeoff.append({"run_name": run_name, "per_100": per_100, "flagged": int(flags.sum()),
                         "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
                         "precision": round(tp / (tp + fp), 3), "recall": round(tp / (tp + fn), 3),
                         "no_change_exam_hours": int(fp) * HOURS_PER_NO_CHANGE_EXAM})
tradeoff = pd.DataFrame(tradeoff)
display(tradeoff)

# The capacity flags match what each run logged.
for run_name, scores in holdout_scores.items():
    row = tradeoff[(tradeoff.run_name == run_name) & (tradeoff.per_100 == 4)].iloc[0]
    logged = mlflow.get_run(run_ids[run_name]).data.metrics
    assert all(int(logged[m]) == row[m] for m in ["tp", "fp", "fn", "tn"]), run_name

# 2024 scores from both candidates (the list itself is set once the candidate is chosen).
scores_2024 = {name: m.predict_proba(X_2024[X_train.columns])[:, list(m.classes_).index(1)]
               for name, m in fitted.items()}

# Capacity check table: batch size, capacity cutoff, strictly above, equal, flagged at capacity.
check = []
for batch, ids, score_sets in [("2023 holdout", X_holdout.index, holdout_scores), ("2024 new", X_2024.index, scores_2024)]:
    for run_name, scores in score_sets.items():
        flags, n_cap, cutoff = capacity_flags(scores, ids)
        check.append({"batch": batch, "run_name": run_name, "batch_size": len(scores), "capacity": n_cap,
                      "capacity_cutoff_score": cutoff, "strictly_above": int((scores > cutoff).sum()),
                      "equal_to_cutoff": int((scores == cutoff).sum()), "flagged_at_capacity": int(flags.sum())})
display(pd.DataFrame(check))

# COMMAND ----------

# DBTITLE 1,Chosen candidate, exports and check table
# 4. The decision and the exports.
# Decision (write your own reason in SUBMISSION.md): CHOSEN_RUN and LIST_PER_100 set the list.
# LIST_PER_100 = 4 is the full capacity (rule 7); a smaller value gives a stricter, shorter list.
CHOSEN_RUN = "logistic_regression"
LIST_PER_100 = 4
assert CHOSEN_RUN in run_ids and 1 <= LIST_PER_100 <= CAPACITY_PER_100
if LIST_PER_100 != CAPACITY_PER_100:
    raise NotImplementedError("A stricter list needs the runs re-logged at that cutoff before export.")

# outputs/holdout_predictions.csv: every eligible 2023 return, per candidate, the flags each run logged.
holdout_rows = []
for run_name, scores in holdout_scores.items():
    flags, _, _ = capacity_flags(scores, X_holdout.index)
    holdout_rows.append(pd.DataFrame({"run_id": run_ids[run_name], "return_id": X_holdout.index,
                                      "change_score": scores, "selected": flags,
                                      "actual_change": y_holdout.astype(int)}))
holdout_predictions = pd.concat(holdout_rows, ignore_index=True)
holdout_predictions.to_csv(OUTPUTS / "holdout_predictions.csv", index=False, float_format="%.17g")

# outputs/new_returns_list.csv: the 500 new returns scored by the chosen candidate, in score order with the tie rule.
new_scores = scores_2024[CHOSEN_RUN]
new_flags, new_cap, new_cutoff = capacity_flags(new_scores, X_2024.index)
new_list = pd.DataFrame({"return_id": X_2024.index, "change_score": new_scores, "selected": new_flags})
order = np.lexsort((new_list["return_id"].to_numpy(), -new_list["change_score"].to_numpy()))
new_list = new_list.iloc[order].reset_index(drop=True)
new_list.to_csv(OUTPUTS / "new_returns_list.csv", index=False, float_format="%.17g")

# Check table for the report, counted from the exported predictions (read back from disk).
hp = pd.read_csv(OUTPUTS / "holdout_predictions.csv", dtype={"return_id": str})
nl = pd.read_csv(OUTPUTS / "new_returns_list.csv", dtype={"return_id": str})
name_of = {v: k for k, v in run_ids.items()}
check_rows = [
    {"check": "baseline: learn majority class", "tax_years": "2020-2022", "batch_size": len(train)},
    {"check": "baseline: measure accuracy", "tax_years": "2023", "batch_size": len(holdout),
     "note": f"accuracy {baseline_accuracy:.4f}"},
]
for label, frame in [(f"2023 {name_of[r]}", hp[hp.run_id == r]) for r in run_ids.values()] + [(f"2024 {CHOSEN_RUN}", nl)]:
    s = frame["change_score"].to_numpy()
    cap = len(s) * CAPACITY_PER_100 // 100
    cut = np.sort(s)[::-1][cap - 1]
    check_rows.append({"check": label, "tax_years": label[:4], "batch_size": len(s), "capacity": cap,
                       "capacity_cutoff_score": cut, "strictly_above": int((s > cut).sum()),
                       "equal_to_cutoff": int((s == cut).sum()), "flagged": int(frame["selected"].sum())})
check_table = pd.DataFrame(check_rows)
display(check_table)

# Agreement checks: exports vs. logged metrics, capacity, row counts.
for run_name, rid in run_ids.items():
    f = hp[hp.run_id == rid]
    logged = mlflow.get_run(rid).data.metrics
    tp = int(((f.selected == 1) & (f.actual_change == 1)).sum()); fp = int(((f.selected == 1) & (f.actual_change == 0)).sum())
    fn = int(((f.selected == 0) & (f.actual_change == 1)).sum()); tn = int(((f.selected == 0) & (f.actual_change == 0)).sum())
    assert (tp, fp, fn, tn) == tuple(int(logged[m]) for m in ["tp", "fp", "fn", "tn"]), run_name
    assert np.isclose(tp / (tp + fp), logged["precision"]) and np.isclose(tp / (tp + fn), logged["recall"])
    assert len(f) == len(holdout) and f.return_id.is_unique and f.selected.sum() == len(holdout) * 4 // 100
assert len(nl) == 500 and nl.return_id.is_unique and nl.selected.sum() == new_cap == 20
assert nl.selected.iloc[:new_cap].all() and not nl.selected.iloc[new_cap:].any()
print(f"Chosen: {CHOSEN_RUN} (run {run_ids[CHOSEN_RUN]}); 2024 list = {int(nl.selected.sum())} of {len(nl)} "
      f"returns, capacity cutoff {new_cutoff:.6f}. Ties at the cut: lower return_id first.")
display(nl.head(new_cap))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Make the list defensible
# MAGIC See CHALLENGE.md, outcome 5, and rules 3 and 8.
# MAGIC The given cell below shows each feature’s contribution for one return, for either model type: call
# MAGIC `pushes(model, X_train, X_return)` with your chosen model (or its pipeline), the training rows
# MAGIC it learned from, and a one-row table for the return. Read the unit it prints before you
# MAGIC write a number: a logistic regression's pushes are in log-odds, a tree's in score.
# MAGIC
# MAGIC For example, if your 2024 feature table is indexed by return ID, take the top return
# MAGIC from your final list and pass `X_2024.loc[[top_return_id], X_train.columns]` as the one-row
# MAGIC input. Use the same feature columns and order as during training.
# MAGIC
# MAGIC SHAP comes from the `%pip install shap` cell at the top. Each call prints a line that starts
# MAGIC "Background dataset has … Subsampling to 100": it is normal.

# COMMAND ----------

# Given: each feature's push on one return's output, from SHAP, for a logistic regression or a tree.
import pandas as pd

try:
    import shap
except ImportError:
    raise ImportError("Run the pinned %pip install cell at the top, then the restartPython cell. "
                      "Rerun setup and your model cells before this cell.")


def pushes(model, X_train: pd.DataFrame, X_return: pd.DataFrame, *, change_label=None) -> pd.DataFrame:
    """How far each feature moved X_return's output from that of a return with average values.

    model: a fitted LogisticRegression or DecisionTreeClassifier, or a Pipeline ending in one.
    X_train: the training features. X_return: one row with the same columns in the same order.
    A pipeline must preserve the feature names and order (for example, a StandardScaler).
    For a different label encoding, pass the fitted class that means change as change_label.
    """
    if len(X_return) != 1 or not X_return.columns.equals(X_train.columns):
        raise ValueError("Supply one return with the training features in the same order.")
    steps = getattr(model, "steps", None)
    estimator = steps[-1][1] if steps else model
    classes = list(estimator.classes_)
    if change_label is None:
        change_label = "change" if "change" in classes else 1
    if len(classes) != 2 or change_label not in classes:
        raise ValueError("Supply a binary classifier and set change_label to the class that means change.")
    change_index = classes.index(change_label)

    background, row = X_train, X_return
    if steps and len(steps) > 1:
        preprocessing = model[:-1]
        if (not hasattr(preprocessing, "get_feature_names_out")
                or list(preprocessing.get_feature_names_out()) != list(X_train.columns)):
            raise ValueError("For transformed features, call pushes with the final estimator and the "
                             "transformed training and return DataFrames, labelled with their output features.")
        background = preprocessing.transform(X_train)
        row = preprocessing.transform(X_return)

    if hasattr(estimator, "coef_"):
        # Binary logistic coefficients explain classes_[1]; the other class has opposite log-odds.
        values, unit = shap.LinearExplainer(estimator, background).shap_values(row), "log-odds"
        if change_index == 0:
            values = -values
    else:
        values, unit = shap.TreeExplainer(estimator, background).shap_values(row), "score"
        if isinstance(values, list):
            values = values[change_index]
        else:
            values = values[..., change_index]
    table = pd.DataFrame({"feature": list(X_train.columns), "value": X_return.iloc[0].tolist(),
                          "push": [round(float(v), 3) for v in values[0]]})
    print(f"Pushes in {unit}, largest first. A push is evidence of what moved the score, never a finding.")
    return table.reindex(table["push"].abs().sort_values(ascending=False).index).reset_index(drop=True)

# COMMAND ----------

# DBTITLE 1,Top return pushes and group A/B selection rates
# 5. Make the list defensible.
# (a) What moved the score of the return at the top of the 2024 list.
chosen_model = fitted[CHOSEN_RUN]
top_return_id = nl.loc[0, "return_id"]
assert nl.loc[0, "selected"] == 1
print(f"Top 2024 return: {top_return_id}, change_score {nl.loc[0, 'change_score']:.4f}")
top_pushes = pushes(chosen_model, X_train, X_2024.loc[[top_return_id], X_train.columns])
display(top_pushes)
print("Training averages for comparison:")
display(X_train.mean().round(3).to_frame("train_mean").T)

# (b) Share of each group's eligible 2023 returns the chosen candidate's final flags take.
# synthetic_group is used here only, never as a feature (rule 3).
chosen_flags = hp[hp.run_id == run_ids[CHOSEN_RUN]].set_index("return_id")["selected"]
groups = holdout.set_index("return_id")[["synthetic_group"]].join(chosen_flags)
assert len(groups) == len(holdout) and groups["selected"].notna().all()
group_rates = (groups.groupby("synthetic_group")["selected"].agg(selected="sum", eligible="count")
               .assign(rate_pct=lambda d: (100 * d.selected / d.eligible).round(2)).reset_index())
display(group_rates)
gap_pp = group_rates["rate_pct"].max() - group_rates["rate_pct"].min()
print(f"Gap: {gap_pp:.2f} percentage points (higher rate minus lower). "
      "The comparison alone cannot say what caused a difference.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Two tasks: trained model or prompting; the report and the exports
# MAGIC See CHALLENGE.md, outcome 6, and "What to submit and how it is checked".
# MAGIC For each task, write your choice, your reasons and who checks the output in SUBMISSION.md:
# MAGIC - the cover-sheet summary;
# MAGIC - letters about paying over time, each sent to one of three teams.
# MAGIC
# MAGIC Write SUBMISSION.md beside this notebook and the exports under `OUTPUTS`, at the root of your fork's Git folder.

# COMMAND ----------

# DBTITLE 1,Final export checks and versions
# 6. Final checks on the three exports, and the versions for "Files and limits".
import platform
import shap

runs_back = pd.read_csv(OUTPUTS / "runs.csv")
hp_back = pd.read_csv(OUTPUTS / "holdout_predictions.csv", dtype={"return_id": str})
nl_back = pd.read_csv(OUTPUTS / "new_returns_list.csv", dtype={"return_id": str})
assert list(hp_back.columns) == ["run_id", "return_id", "change_score", "selected", "actual_change"]
assert list(nl_back.columns) == ["return_id", "change_score", "selected"]
assert set(hp_back.run_id) == set(runs_back.run_id) == set(run_ids.values())
assert hp_back.groupby("run_id").size().eq(len(holdout)).all()
assert set(hp_back.selected) <= {0, 1} and set(hp_back.actual_change) <= {0, 1} and set(nl_back.selected) <= {0, 1}
assert set(nl_back.return_id) == set(new.return_id)
# No user name or notebook path in any export.
for path in ["runs.csv", "holdout_predictions.csv", "new_returns_list.csv"]:
    text = (OUTPUTS / path).read_text()
    assert workspace_user not in text and "/Users/" not in text and "/Workspace" not in text, path

display(pd.DataFrame([{
    "chosen_run": CHOSEN_RUN, "chosen_run_id": run_ids[CHOSEN_RUN],
    "closed_returns_version": CLOSED_VERSION, "new_returns_version": NEW_VERSION,
    "python": platform.python_version(), "scikit_learn": sklearn.__version__, "mlflow": mlflow.__version__,
    "shap": shap.__version__, "numpy": np.__version__, "pandas": pd.__version__,
    "seed": SEED, "tie_rule": "higher score first, then lower return_id"}]).T.rename(columns={0: "value"}))
print("All export checks passed.")