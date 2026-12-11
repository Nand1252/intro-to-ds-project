CODEBENCH: VERIFIED SETUP AND RUN INSTRUCTIONS

Tested in this CodeBench project on Linux with Python 3.12.3.
Open the Final Project Submission folder, click +, and choose Terminal.
If the terminal opens in your home directory, run:
  cd "$HOME/assignments/Final Project Submission"

Create an isolated environment outside the submitted folder:
  python3.12 -m venv "$HOME/.venvs/purchase-intent-final"
  source "$HOME/.venvs/purchase-intent-final/bin/activate"
  python -m pip install -r requirements.txt
  python -m pip check

Run the tests and verify the report's supplied results:
  python -m unittest discover -s code -p "test_*.py"
  python run_final.py --stage verify --output final_results

Run the complete experiment from scratch:
  python run_final.py --output my_codebench_run
  python inspect_results.py --output my_codebench_run
Use a new output name for a fresh run. An existing completed folder is verified and reused.
Expected success: six tests OK, then VERIFIED with status PASS, 11 experiments and 18,997 predictions.
The full run performs 54 validation fits and creates all six figures, models, metrics and SQLite tables.
Data are included at data/online_shoppers_intention.csv; no API key or external dataset download is needed.
Internet access is needed for installing dependencies. No GPU or separate database server is required.
Reactivate the environment each time you open a new terminal.

VERIFIED RESULTS AND CROSS-PLATFORM LIMITATION
The complete CodeBench run is retained in codebench_reproduction/.
Installation, tests, verification and inspection logs are codebench_*.log in this folder.
The report tables use the original Mac run in final_results/.
Both runs pass internal consistency checks. Retraining on CodeBench is not numerically identical:
the primary random forest has AP 0.282852, precision 0.203851, recall 0.833333 and cutoff 0.13,
versus AP 0.282401, precision 0.183503, recall 0.916667 and cutoff 0.10 in the original run.
The same primary family and hyperparameter settings were selected. Forest results differ across
these environments; the exact low-level cause was not isolated. The README does not promise
bitwise-identical retraining across operating systems. Neither run was retuned using December results.
To check the exact reported values, verify final_results and inspect its persisted predictions.

PREDICTING ONLINE PURCHASE INTENT FROM BROWSING BEHAVIOR
Nandan Ranadive — CS 439 — Final project

START HERE
This is an individual project. The final report is Final_Report.pdf; an editable Word copy is available separately.
This folder is the self-contained final grading copy. Original interim artifacts remain in the parent project.
The FINAL implementation is run_final.py plus code/. Its outputs are under final_results/.
No API key, database server, paid account, or data download is needed to run the included project.

ENVIRONMENT
Tested on macOS Apple Silicon with Python 3.12.16. Use Python 3.12.
requirements.txt installs the exact tested dependency lock in requirements-lock.txt.
SQLite is part of Python's standard library. Internet is needed only for package installation.
The data and Python source use portable paths; there are no user-specific absolute paths in the code.
macOS and Linux CodeBench execution have now been tested; Windows was not executed.

SETUP ON macOS OR LINUX
Open Terminal in the folder containing run_final.py, then run these commands individually:
  python3.12 -m venv .venv
  source .venv/bin/activate
  python -m pip install --upgrade pip
  python -m pip install -r requirements.txt
  python --version
The last command should show Python 3.12.x. Do not use an older system Python or sudo pip.

SETUP ON WINDOWS POWERSHELL
Open PowerShell in the folder containing run_final.py:
  py -3.12 -m venv .venv
  .\.venv\Scripts\python.exe -m pip install --upgrade pip
  .\.venv\Scripts\python.exe -m pip install -r requirements.txt
Use .\.venv\Scripts\python.exe in place of python in the commands below; activation is unnecessary.

RUN THE COMPLETE FINAL EXPERIMENT FROM SCRATCH
  python run_final.py --output reproduced_final
This performs 54 chronological validation fits, selects settings without using December,
fits nine model/feature combinations and one duplicate sensitivity model, freezes their settings,
evaluates December, runs a 1,000-resample grouped bootstrap, builds the SQLite database, and saves figures.
It uses CPU only and caps numerical threads at two. Allow several minutes depending on hardware.
Wait until the terminal prints VERIFIED with status PASS and returns to the prompt.

OUTPUT SAFETY AND REPEATED RUNS
If a folder already contains final scores, the command verifies and reuses them instead of silently
retraining or replacing the December evaluation. Use a new name such as --output reproduced_final_2
to reproduce the same predeclared procedure again. Reproducing identical settings is not a new tuning
experiment. Do not modify settings based on December outcomes and call the resulting score a fresh test.
The original CSV and interim outputs are never overwritten by run_final.py.

RUN CHECKS
  python -m unittest discover -s code -p "test_*.py"
  python run_final.py --stage verify --output reproduced_final
The first command runs six fast invariant tests. The second validates SQLite integrity, foreign keys,
source and frozen-plan hashes, split/group separation, all stored December predictions, and metrics
recomputed from those predictions. To inspect the supplied run instead:
  python run_final.py --stage verify --output final_results
A PASS for supplied files checks their consistency; it is not the same as retraining. Use the full
reproduction command above to demonstrate end-to-end execution.

OPTIONAL STAGES
  python run_final.py --stage prepare --output new_experiment
  python run_final.py --stage evaluate --output new_experiment
Prepare uses February–October rolling validation and November thresholds. Evaluate consumes its frozen
plan and fitted models. These are the two stages used for the supplied final run.

READ THE OUTPUTS
final_scores.csv: 11 December evaluations; AP, precision, recall, F1, accuracy, Brier score and confusion counts.
rolling_validation.csv: all 54 fold results, including training size and validation prevalence.
candidate_scores.json: mean rolling AP for all 18 candidate configurations.
frozen_plan.json: exact selection rule, primary model, thresholds, feature lists and model hashes.
uncertainty.json: 95% grouped-bootstrap intervals for the primary family across feature sets and paired AP difference.
subgroup_errors.csv: primary-model errors by visitor type and weekend status.
primary_session_predictions.csv: every December session's primary probability, prediction and error type.
threshold_comparison.json: selected November threshold versus fixed 0.5, without December optimization.
validation_importance.csv: permutation importance measured on November, not the final test.
monthly_summary.csv and behavior_by_outcome.csv: descriptive evidence behind the report.
final.sqlite: sessions, splits, experiments and predictions with enforced keys and indexes.
figures/: six charts generated by Matplotlib and saved as PNGs; no pop-up window is expected.
verification.json: saved independent consistency checks.

DATABASE EXAMPLES
  python inspect_results.py --output reproduced_final
This prints the results table, table counts and confusion totals from SQLite using SQL joins.
The underlying example SQL is in code/sample_queries.sql.

METHOD SUMMARY
Three rolling splits tune settings: train through May -> June/July; train through July -> August/September;
train through September -> October. Mean validation AP selects among two settings for each family.
The primary family is selected without PageValues by that same score. Models then fit February–October.
November maximizes validation F1 over thresholds 0.05–0.95; ties choose the higher threshold.
Models are NOT refitted on November. December is the held-out final test.
Primary features exclude PageValues. Full features include it. Conservative features also exclude
BounceRates and ExitRates. All add product-page seconds per page, with explicit zero-count handling.
Exact duplicate summaries are retained in the main analysis; the registered sensitivity removes them
from training and threshold validation while evaluating the same December rows. The original fingerprint includes Month, so separation across temporal partitions does not rule out matching behavior across months; see the separate cross-month audit. Unknown categories are encoded safely by training-only encoders.

LIMITATIONS
The dataset contains Month but no precise timestamp or explicit year; comparisons are month-level,
not daily forecasts or proof of holiday causation. Inputs summarize completed sessions; the study is
retrospective purchase-outcome classification, not a live pre-purchase intervention system.
PageValues is transaction-related and its pre-decision availability is uncertain. Bootstrap intervals
hold the fitted model fixed and only describe within-December sampling variation, not future drift.
Thresholds selected on November need not have a good business cost tradeoff in December.
December was scored only after choices were frozen. The saved plan must not be retrospectively optimized.

DATA SOURCE AND ACKNOWLEDGMENTS
Sakar, C. and Kastro, Y. (2018). Online Shoppers Purchasing Intention Dataset. UCI Machine Learning Repository.
https://doi.org/10.24432/C5F88Q
https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset
License: Creative Commons Attribution 4.0, https://creativecommons.org/licenses/by/4.0/
The original CSV is included unchanged; retain this attribution if redistributing it.
Reference study: Sakar et al. (2019), Neural Computing and Applications 31, 6893–6908.
https://doi.org/10.1007/s00521-018-3523-0
scikit-learn documentation: https://scikit-learn.org/stable/
OpenAI Codex assisted with implementation and writing.
The student is responsible for understanding the project, reviewing the evidence, revising the writing,
and complying with the course's disclosure and originality requirements.

VERIFIED CLEAN REPRODUCTION
A fresh Python 3.12 virtual environment installed the pinned requirements successfully.
The six tests and full pipeline passed from a separate copy of the code and data.
Final scores and primary predictions reproduced to numerical tolerance, and uncertainty results matched exactly.
Evidence is saved in final_results/reproducibility_check.json and clean_environment_*.log.

POST-HOC RUBRIC AUDIT
Run after activating the environment:
  python audit_project.py --results final_results
Outputs in rubric_audit/: cross_month_overlap.csv, development_spearman.csv, audit_summary.json.
This reads frozen models and predictions; it does not retrain, choose cutoffs, or overwrite final results.
It checks all ten model hashes, database/CSV agreement, feature correlations, cost tradeoffs,
and cross-month matching behavior with Month omitted from the fingerprint.
The original month-inclusive fingerprint does not establish user independence.
