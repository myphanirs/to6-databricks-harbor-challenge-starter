# Report to the Harbor examination group

Complete this file in Databricks, at the root of your public fork of the Harbor starter. Keep its README.md as the task's navigation page. Write for the group's
manager; name the notebook section or export that holds each number. To hand in, commit and
push this file, `notebook.py` and your exports in `outputs/` to your fork's `main`, then submit
your fork's base URL, `main` and the final commit SHA in Classroom
([START_HERE.md](START_HERE.md), step 4).

## The group's result

`exam_result` records the result of a closed examination: `change` or `no change`. An empty value
means the examination had not closed, so it is neither outcome; those 210 returns are left out.
Counts before training (notebook section 1, cell "Pin inputs, count the label, set the baseline"):

| Tax year | Empty (not closed) | change | no change | Total |
|---|---|---|---|---|
| 2020 | 50 | 62 | 588 | 700 |
| 2021 | 50 | 77 | 573 | 700 |
| 2022 | 50 | 53 | 647 | 750 |
| 2023 | 60 | 95 | 905 | 1060 |

The majority class learned on the 2,000 closed 2020-2022 returns is `no change`. Predicting it for
the 1,000 closed 2023 returns gives accuracy **0.905**: every candidate must beat it on those returns.

## What the model learns from

Every feature is on the filed Form 1040 or in filing records that exist before the return is filed,
so it is known when a new return is scored (notebook section 2, cell "Build features known at scoring time").

| Feature | Source field | Reason | Timing |
|---|---|---|---|
| wages_amt | wages_amt | size of reported wage income | Form 1040 body, when filed |
| wages_prior_year_amt | wages_prior_year_amt | previous level of wages | previous year's Form 1040 |
| wages_change_pct | wages_amt, wages_prior_year_amt | sharp year-on-year change in wages | both filed by then |
| agi_amt | agi_amt | overall income level | Form 1040 body, when filed |
| non_wage_income_amt | agi_amt, wages_amt | income beyond wages | Form 1040 body, when filed |
| deduction_amt | deduction_amt | size of the deduction | Form 1040 body, when filed |
| deduction_share_of_agi | deduction_amt, agi_amt | deduction large for the income | Form 1040 body, when filed |
| total_tax_amt | total_tax_amt | tax reported | Form 1040 body, when filed |
| withholding_amt | withholding_amt | tax withheld (empty filled, see below) | Form 1040 body, when filed |
| withholding_missing | withholding_amt | 1 where the extract holds no amount | Form 1040 body, when filed |
| withholding_minus_tax_amt | withholding_amt, total_tax_amt | refund or balance due (0 where withholding is empty) | Form 1040 body, when filed |
| prior_year_amended | prior_year_amended | previous year's return was amended | filing records, before this return |

Left out: `return_id`, `tax_year`, `filer_zip` (location, rule 2), `synthetic_group` (rule 3),
`posted_adjustment_amt` (posted when a case closes: leaks the result), `exam_result`.

Empty withholding (157 train, 100 holdout, 49 new) is filled with the 2020-2022 median, 5,810, and
flagged by `withholding_missing`, so it stays apart from a true 0 (92 train, 46 holdout, 28 new).

## Two candidates, from the record

Both learned from 2020-2022 only; settings chosen by 5-fold cross-validation inside 2020-2022
(seed 42). Values read back from MLflow (notebook section 3; `outputs/runs.csv`). Accuracy is for
the 40 capacity flags on the 1,000 closed 2023 returns.

| Run name | Run ID | Settings | Accuracy | Baseline | ROC AUC | Average precision |
|---|---|---|---|---|---|---|
| logistic_regression | 35c4280cf40046909d6029340c2a7769 | scaler + LogisticRegression, C=1 | 0.921 | 0.905 | 0.810 | 0.450 |
| decision_tree | 67046e3becdd422baf1fbd259b2c9435 | DecisionTree, max_depth 4, min_samples_leaf 25 | 0.911 | 0.905 | 0.784 | 0.340 |

Both beat the baseline; logistic regression ranks the 2023 returns better on every measure recorded.

## Which error costs more for this group, and the list

**[TO WRITE IN YOUR OWN WORDS: which error costs more for Harbor, and why.]**

On the 1,000 closed 2023 returns, at the capacity of 4 per 100 (40 flagged):

| Run | TP | FP | FN | TN | Precision | Recall |
|---|---|---|---|---|---|---|
| logistic_regression | 28 | 12 | 67 | 893 | 0.700 | 0.295 |
| decision_tree | 23 | 17 | 72 | 888 | 0.575 | 0.242 |

Stricter lists with logistic regression (notebook section 4, "2023 error trade-off" cell):
3 per 100 gives TP 21, FP 9, FN 74; 2 per 100 gives TP 16, FP 4, FN 79; 1 per 100 gives TP 9, FP 1, FN 86.
FP costs about 6 examiner hours each (72 hours at capacity).

Chosen: **logistic_regression** at the full capacity, 4 per 100.
**[TO WRITE: how your sentence above decided the candidate and the threshold.]**

Tie rule: a higher score comes first; returns with the same score are taken in order of lower
`return_id` until the capacity is filled, so the list never exceeds capacity. On these batches
logistic regression has one return at the cutoff score (2023: 39 above, 1 equal; 2024: 19 above,
1 equal), so no tie decided who is on the list. **[TO WRITE: how the group chooses between tied returns in practice.]**

Capacity thresholds: 2023 holdout 0.474595 (logistic_regression) and 0.696970 (decision_tree; 22 above,
19 equal); 2024 new 0.522132 (logistic_regression). The 2024 list holds **20 of the 500 returns**:
`outputs/new_returns_list.csv`, rows with `selected = 1`, in score order.

### Checks from the submitted notebook

From the notebook cell "Chosen candidate, exports and check table" (counted from the exported files):

| Check | Tax years | Batch size | Capacity | Capacity cutoff score | Strictly above | Equal | Flagged |
|---|---|---|---|---|---|---|---|
| baseline: learn majority class | 2020-2022 | 2000 | | | | | |
| baseline: measure accuracy (0.9050) | 2023 | 1000 | | | | | |
| logistic_regression | 2023 | 1000 | 40 | 0.4745950073155367 | 39 | 1 | 40 |
| decision_tree | 2023 | 1000 | 40 | 0.696969696969697 | 22 | 19 | 40 |
| logistic_regression (chosen) | 2024 | 500 | 20 | 0.5221317969569977 | 19 | 1 | 20 |

## Why a return is on the list

Top return: **HN-2024-0008** (change_score 0.9754). Pushes in log-odds from the notebook's `pushes` cell (section 5):
wages_change_pct -0.65 (+2.948), deduction_share_of_agi 2.64 (+2.754), wages_prior_year_amt 17,230 (+0.830),
withholding_missing 1 (+0.806), wages_amt 6,020 (-0.760), agi_amt 11,020 (-0.698), total_tax_amt 0 (+0.591).

**[TO WRITE: two sentences for an examiner. What moved the score most was the 65% drop in wages from the prior
year and a deduction about 2.6 times the AGI (training average 0.46), with no withholding amount in the extract;
the low wages and AGI pulled the score down somewhat. Say it in your words; it says what moved the score, not a finding.]**

## Groups A and B

Chosen candidate's final flags on the 1,000 closed 2023 returns (notebook section 5):

| Group | Selected | Eligible | Rate |
|---|---|---|---|
| A | 30 | 663 | 4.52% |
| B | 10 | 337 | 2.97% |

Gap: **1.55 percentage points** (A higher). **[TO WRITE: what the comparison tells the examiner
and what remains unknown; the comparison alone cannot tell Harbor what caused the difference.]**

## Two tasks: trained model or prompting

For each task: your choice, your reasons by the labelled data the group has, the cost (to build,
and to run) and the harm of a wrong answer, and who checks the output.

### The cover-sheet summary

**[TO WRITE: your choice, reasons (labelled data: no past summaries marked good or bad), cost to build and run,
harm of a wrong summary, and who checks the output.]**

### Letters about paying over time, sent to one of three teams

**[TO WRITE: your choice, reasons (labelled data: 6,000 past letters each marked with its team; about 40 a week),
cost to build and run, harm of a misrouted letter (it waits until the wrong team sends it on), and who checks the output.]**

## Files and limits

Files: `outputs/runs.csv`, `outputs/holdout_predictions.csv`, `outputs/new_returns_list.csv`.

* Notebook source commit SHA: **[TO FILL after committing notebook.py]**
* Chosen MLflow run: logistic_regression, `35c4280cf40046909d6029340c2a7769`
* Inputs: `training.to6_challenge4_inputs.closed_returns` version 34; `new_returns` version 13 (Delta time travel)
* Python 3.12.3; scikit-learn 1.7.2; MLflow 3.12.0; SHAP 0.49.1; numpy 2.3.4; pandas 2.3.3
* Seed 42 (cross-validation folds, models); rows sorted by `return_id`; tie rule: higher score, then lower `return_id`
* Regenerate: open `notebook` on the assigned serverless Python 3.12 environment, run all cells top to
  bottom (install SHAP, restart Python, then the rest). A replay creates new run IDs; match candidates by run name.

Not checked: **[TO FILL: e.g. whether the replay reproduces identical scores on another environment.]**
