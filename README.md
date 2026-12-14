# Student Risk Prediction (COSC 329)

Author: Liu Shuai

## Project Overview

This project compares five machine learning classifiers to predict whether a student is at risk of failing or withdrawing from a course. The predictions are based on assessment records and online learning activities collected by the halfway point of the course.

The dataset used is the Open University Learning Analytics Dataset (OULAD).

The five classifiers used in this project are:

- Random Forest
- XGBoost
- Logistic Regression
- Support Vector Machine (SVM)
- Gaussian Naive Bayes

## What's Included

| Source File | Description |
|---|---|
| `src/explore_data.py` | Dataset exploration and summary |
| `src/preprocess.py` | Midpoint filtering and binary label generation |
| `src/features.py` | Extracting 15 engagement, forum, and assessment features |
| `src/models.py` | Initializing the five classifiers and training pipelines |
| `src/evaluate.py` | Cross-validation, evaluation, and result saving |
| `src/visualize.py` | Generating the six result charts |
| `requirements.txt` | Required Python packages |
| `data/` | Local dataset and generated feature data |
| `results/` | Experimental results and charts |

## Dataset and Setup

Download OULAD from the official website:

https://research.stem.open.ac.uk/ouanalyse/dataset/

Extract the seven CSV files into a `data/` folder at the root of the repository. Do not put them inside `src/`.

The directory structure should look like this:

```text
data/
├── courses.csv
├── studentInfo.csv
├── studentRegistration.csv
├── assessments.csv
├── studentAssessment.csv
├── vle.csv
└── studentVle.csv
```

The original dataset contains 32,593 student-course records. After preprocessing, 24,592 records remain.

| Class | Records | Percentage |
|---|---:|---:|
| Not at risk | 15384 | 62.56% |
| At risk | 9208 | 37.44% |

The original dataset and generated feature CSV are not included in the repository due to their size.

### Python Environment

I developed this project using Python 3.12.

Clone the repository and enter the project directory:

```powershell
git clone https://github.com/Rorschach0221/cosc329-student-risk-prediction.git
cd cosc329-student-risk-prediction
```

On Windows PowerShell, create and activate a virtual environment:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On macOS or Linux, use:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## How to Run

Run all commands from the root directory of the repository.

### Data Preparation

```powershell
python src/explore_data.py
python src/preprocess.py
python src/features.py
```

The first two scripts print dataset and preprocessing summaries to the console.

The feature extraction script generates `data/processed_features.csv`, which contains 24,592 rows and 19 columns, including 15 input features, three identifying columns, and one target column.

### Short Test

To check whether the training and evaluation process works without waiting for the full experiment, run:

```powershell
python src/evaluate.py --trials 1 --folds 2
```

This runs all five models using two folds.

### Preliminary Experiment

```powershell
python src/evaluate.py --trials 1 --folds 10
```

This runs one trial of 10-fold cross-validation for all five models.

The results from the smaller experiments are saved separately from the full experiment results.

### Full Experiment

```powershell
python src/evaluate.py --trials 25 --folds 10
```

The full experiment fits 1,250 models and took about two hours on my computer. Most of the execution time came from SVM.

The actual execution time may vary depending on the hardware.

### Generate Charts

```powershell
python src/visualize.py
```

If the full experiment CSV files already exist in `results/`, the charts can be regenerated without training the models again.

## Evaluation Method

The original final results are converted into two classes:

- Class 0: Pass or Distinction
- Class 1: Fail or Withdrawn

Students who had already withdrawn on or before the halfway point, or had not registered by that point, are excluded.

I used 25 trials of 10-fold StratifiedGroupKFold cross-validation. Student IDs are used for grouping to prevent records from the same student from appearing in both the training and testing sets within a fold.

StandardScaler and SMOTE are applied inside the training pipeline rather than to the entire dataset.

The models are evaluated using:

- Precision
- Recall
- F1 score
- ROC-AUC
- Execution time

All classification metrics are calculated on the held-out test folds.

## Results

The following results are averaged across the 25 trials of the full experiment.

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| Random Forest | 0.7811 | 0.7256 | 0.7522 | 0.8808 |
| XGBoost | 0.7747 | 0.7471 | 0.7606 | 0.8889 |
| Logistic Regression | 0.7321 | 0.7352 | 0.7336 | 0.8702 |
| SVM | 0.7761 | 0.7400 | 0.7575 | 0.8756 |
| Naive Bayes | 0.7700 | 0.6049 | 0.6774 | 0.8304 |

XGBoost achieved the highest F1 score, recall, and ROC-AUC. Random Forest achieved the highest precision.

SVM performed close to XGBoost in terms of F1 score but required considerably more execution time.

Naive Bayes was the fastest model but had the lowest recall and F1 score.

### Average Execution Time

| Model | Time per Fold (Seconds) |
|---|---:|
| Random Forest | 0.9021 |
| XGBoost | 0.5311 |
| Logistic Regression | 0.4945 |
| SVM | 16.2277 |
| Naive Bayes | 0.4325 |

## Testing and Validation

Three experimental configurations were used during project development.
The standard deviation values in the single-trial summary files are empty because only one trial was performed.

| Experiment | Trials | Folds | Model Fits |
|---|---:|---:|---:|
| Short test | 1 | 2 | 10 |
| Preliminary experiment | 1 | 10 | 50 |
| Full experiment | 25 | 10 | 1250 |

I did not write a separate unit test suite, but the project includes data validation checks and repeated model evaluation.

- `preprocess.py` checks record counts, class distribution, duplicate records, and missing cutoff values.
- `features.py` checks the processed dataset dimensions, missing values, and duplicate records.
- `evaluate.py` includes an assertion to check that training and testing student IDs do not overlap.
- `visualize.py` checks the experiment result data before generating charts.
- The saved result files were checked for missing values and consistency.

The processed feature dataset contains 24,592 records, with no missing feature values or duplicate student-course records.

All three experimental configurations have saved results, containing a total of 1,310 fold-level model evaluation records.

The full experiment results contain 1,250 fold records and 125 trial-level records.

## Output Files

### Full Experiment Results

- `results/full_fold_results.csv`: Metrics and runtime for each fold.
- `results/full_trial_results.csv`: Average results across the ten folds for each trial.
- `results/full_summary.csv`: Mean and standard deviation across the 25 trials.

### Preliminary and Short Test Results

- `results/test_1x10_fold_results.csv`
- `results/test_1x10_trial_results.csv`
- `results/test_1x10_summary.csv`
- `results/test_1x2_fold_results.csv`
- `results/test_1x2_trial_results.csv`
- `results/test_1x2_summary.csv`

### Visualization Files

- `results/model_comparison.png`
- `results/precision_trials.png`
- `results/recall_trials.png`
- `results/f1_trials.png`
- `results/roc_auc_trials.png`
- `results/runtime_comparison.png`

The charts compare the performance, stability, and execution time of the five models.

## Project Status

The main project features have been completed:

- [x] Dataset exploration
- [x] Data preprocessing and binary classification labels
- [x] Midpoint prediction cutoff
- [x] Extraction of 15 input features
- [x] Implementation of five classification models
- [x] Feature standardization and SMOTE
- [x] Grouped cross-validation
- [x] Preliminary and short experiments
- [x] Full 25-trial experiment
- [x] Performance and runtime comparison
- [x] Result visualization

The completed experiments and their results are available for review. The setup has not been independently tested on a fresh machine.

## Known Limitations

- The full experiment takes a relatively long time to run, mainly because of SVM.
- The prediction cutoff is fixed at 50% of the course duration.
- The models have not been tested on unseen courses or students from other universities.
- Assessment scores are filtered using submission dates rather than actual grade release dates. This may affect how accurately the experiment represents information available at the halfway point.
- Replacing missing feature values with zero may reduce the distinction between missing information and actual zero values.
- SMOTE may generate fractional values for count-based features.
- Hyperparameters were fixed and were not extensively tuned.
- Online learning activity does not fully represent student engagement.

This project is a comparison of machine learning models rather than a deployable academic intervention system.

## Future Improvements

If I had more time to continue this project, I would consider the following improvements:

- Compare prediction cutoffs at 25%, 50%, and 75%.
- Perform hyperparameter tuning.
- Compare SMOTE with class weighting.
- Analyze feature importance.
- Test different classification thresholds.
- Evaluate the models using other courses or datasets.

## References

Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2017). Open University Learning Analytics Dataset. Scientific Data, 4, 170171.

https://doi.org/10.1038/sdata.2017.171

- OULAD: https://research.stem.open.ac.uk/ouanalyse/dataset/
- Scikit-learn: https://scikit-learn.org/stable/
- XGBoost: https://xgboost.readthedocs.io/
- Imbalanced-learn: https://imbalanced-learn.org/stable/
