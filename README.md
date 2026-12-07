# Portuguese Bank Marketing: Term Deposit Prediction

An end-to-end machine learning study of Portuguese bank marketing campaign data to predict whether a customer subscribes to a term deposit.

## Problem statement

Can historical campaign and customer information help identify customers more likely to subscribe to a term deposit? This project explores the question as a binary classification task using the UCI Bank Marketing dataset.

## Project overview

| Item | Details |
|---|---|
| Domain | Banking and direct marketing |
| Task | Binary classification |
| Target | `y`: `yes` or `no` |
| Dataset | UCI Bank Marketing (`bank-additional-full.csv`) |
| Main artifact | Jupyter Notebook |
| Language | Python |

## Workflow

1. Exploratory data analysis: inspect data types, descriptive statistics, hidden missing values (`unknown`), duplicates, target imbalance, and feature relationships.
2. Data preparation: handle categorical unknowns, encode variables, engineer a `never_contacted` indicator from the special `pdays` value, and prepare numerical features.
3. Imbalance handling: use SMOTE on the training partition.
4. Model training and comparison: Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, XGBoost, and RBF Support Vector Machine.
5. Evaluation: accuracy, precision, recall, F1-score, ROC-AUC, confusion matrix, classification report, and ROC curves.

## Important methodology notes

- `duration` is excluded from the predictive feature set because call duration is known only after a call ends; including it can create target leakage for a pre-call prediction use case.
- For a stricter evaluation, fit imputation and encoding steps on training data only, preferably in a scikit-learn `Pipeline` / `ColumnTransformer`.
- Place SMOTE inside an `imblearn` pipeline for cross-validation so each fold resamples only its training data.
- Select the model using validation or cross-validation results, then evaluate it once on a held-out test set. Avoid selecting the best model directly on test-set F1.
- Scaling is important for Logistic Regression and SVM; tree-based models generally do not require it.

## Repository contents

```text
.
├── PRCP_1000_Portuguese_Bank_Marketing_KAKASH.ipynb
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

## Setup

### 1. Clone

```bash
git clone https://github.com/kakashsunny/portuguese-bank-marketing-prediction.git
cd portuguese-bank-marketing-prediction
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\\Scripts\\Activate.ps1
```

macOS / Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the dataset

Download the Bank Marketing dataset from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/222/bank+marketing). Place `bank-additional-full.csv` in the repository root. The notebook loads it with a semicolon separator:

```python
pd.read_csv("bank-additional-full.csv", sep=";")
```

### 5. Run the notebook

```bash
jupyter notebook
```

Open `PRCP_1000_Portuguese_Bank_Marketing_KAKASH.ipynb` and run the cells in order.

## Results

The following metrics were reproduced by running the notebook's preprocessing and evaluation code on `bank-additional-full.csv`, using the fixed 80/20 stratified split (`random_state=42`). Precision, recall, and F1-score refer to the positive `yes` class.

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8250 | 0.3509 | 0.6519 | 0.4563 | 0.7990 |
| Decision Tree | 0.8803 | 0.4720 | 0.5259 | 0.4975 | 0.7807 |
| Random Forest | 0.8799 | 0.4742 | 0.6034 | **0.5311** | 0.8086 |
| Gradient Boosting | 0.9002 | 0.5808 | 0.4106 | 0.4811 | 0.8032 |
| XGBoost | 0.8978 | 0.5625 | 0.4170 | 0.4790 | 0.8044 |
| SVM (RBF) | Not completed |: |: |: |: |

**Best completed model by F1-score: Random Forest (0.5311).** Gradient Boosting has the highest accuracy (0.9002), but its recall for subscribers is lower (0.4106). This illustrates why accuracy alone is not a sufficient selection metric for this imbalanced dataset.

**SVM note:** The exact kernel SVC was replaced with an efficient approximate RBF SVM using a Nystroem RBF feature map (150 components) followed by LinearSVC. It was trained on the original training partition with balanced class weights, rather than on the SMOTE-resampled data. ROC-AUC is calculated from the decision scores, so probability calibration is not required.

These results reproduce the notebook's current implementation; see the methodology notes above before treating them as a final, unbiased estimate.

## Possible business insights to validate

- Compare subscription rates by previous campaign outcome and contact channel.
- Investigate seasonal differences before choosing campaign periods.
- Measure the effect of repeated contacts and possible diminishing returns.
- Treat model scores as lead-prioritization support, not as an automatic decision about customers.

These are hypotheses to validate with controlled campaign experiments, not causal conclusions from observational data.

## Tech stack

Python · Pandas · NumPy · Matplotlib · Seaborn · scikit-learn · imbalanced-learn · XGBoost · Jupyter Notebook

## Dataset and reference

Moro, S., Cortez, P., & Rita, P. (2014). *A data-driven approach to predict the success of bank telemarketing*. Decision Support Systems, 62, 22-31.

Dataset: [UCI Machine Learning Repository: Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing)

## Project status

Educational machine-learning project. The notebook is the primary implementation artifact. Methodology improvements described above should be addressed before interpreting results as production-ready.

## Author

**K. Akash**: B.Tech, Computer Science and Engineering

- GitHub: [@kakashsunny](https://github.com/kakashsunny)

---

If this project helps you understand a classification workflow, consider starring the repository or opening an issue with suggestions.
