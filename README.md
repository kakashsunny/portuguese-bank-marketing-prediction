# 🏦 Who Will Say Yes? Bank Term Deposit Prediction

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)
![scikit_learn](https://img.shields.io/badge/scikit_learn-F7931E?logo=scikitlearn&logoColor=white)

Predicting which bank customers are likely to subscribe to a term deposit, **before the call is made**.

Built on 41,188 records from a Portuguese bank's phone marketing campaigns.

> 🚀 **Calling only the top 20% of customers reaches 65.7% of subscribers.**

![Share of subscribers reached](images/gains.png)

## ✨ Highlights

* 🎯 **Random Forest finds 60% of subscribers** on unseen test data
* 📈 **47% of the customers it flags subscribe**, against an average of about 11%
* 🔒 **No `duration` leakage:** call length is removed because it is unknown before a call
* ⚖️ **Imbalance handled** with SMOTE on training data only
* 🔁 **Six models compared** using 5 fold cross validation

## 📊 Results

| Model | Accuracy | Precision | Recall | F1 | ROC AUC | CV F1 |
|:-|-:|-:|-:|-:|-:|-:|
| **Random Forest** 🏆 | 0.8799 | 0.4742 | 0.6034 | **0.5311** | **0.8087** | **0.4944** |
| Decision Tree | 0.8803 | 0.4720 | 0.5259 | 0.4975 | 0.7807 | 0.4654 |
| Logistic Regression | 0.8250 | 0.3509 | 0.6519 | 0.4563 | 0.7989 | 0.4399 |
| XGBoost | 0.8979 | 0.5648 | 0.4084 | 0.4740 | 0.8018 | 0.4347 |
| SVM (RBF) | 0.8667 | 0.4280 | 0.5442 | 0.4791 | 0.7736 | 0.4323 |
| Gradient Boosting | 0.9003 | 0.5812 | 0.4127 | 0.4827 | 0.8040 | 0.4308 |

The model is selected by cross validated F1. Accuracy alone is misleading here: always predicting "no" scores about 0.887 and finds no subscribers.

![ROC curves for all six models](images/roc_curves.png)

## 💰 Business Value

Test customers ranked by Random Forest probability:

| Customers called | Subscribers reached | Success rate | Times better than random |
|-:|-:|-:|-:|
| 10% | 47.5% | 53.6% | 4.76 |
| 20% | 65.7% | 37.0% | 3.29 |
| 30% | 72.3% | 27.2% | 2.41 |
| 50% | 83.9% | 18.9% | 1.68 |

## 🔍 What Drives Subscriptions?

* **Past success:** 65.1% of previously successful customers subscribed
* **Timing:** March, September, October and December had the highest rates
* **Job:** students and retired customers responded most
* **Contact type:** cellular beat telephone, about 15% against 5%
* **Repeat calls:** the rate fell from 13.0% at one contact to 9.4% at four

These are associations in past data, not proof of cause.

![Previous outcome and contact type](images/campaign_contact.png)

![Age and month](images/age_month.png)

![Job and education](images/job_education.png)

## 🌲 Inside the Model

Economic indicators such as `euribor3m` and `nr.employed` rank highest in feature importance.

![Confusion matrix and feature importance](images/random_forest.png)

## 🛠️ Workflow

1. **Explore:** distributions, `unknown` values, duplicates, class imbalance and correlations
2. **Prepare:** drop `duration`, fill `unknown` with the mode, add a `never_contacted` flag, one hot encode
3. **Split:** stratified 80/20, then scale and apply SMOTE using training data
4. **Compare:** Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, XGBoost and SVM
5. **Recommend:** choose a model and suggest actions for the marketing team

## 🚀 Quick Start

```bash
git clone https://github.com/kakashsunny/portuguese-bank-marketing-prediction.git
cd portuguese-bank-marketing-prediction
pip install -r requirements.txt
jupyter notebook
```

Download the [dataset ZIP](https://d3ilbtxij3aepc.cloudfront.net/projects/CDS-Capstone-Projects/PRCP-1000-ProtugeseBank.zip), place `bank-additional-full.csv` in the project folder, then open `PRCP_1000_Portuguese_Bank_Marketing_KAKASH.ipynb` and run all cells.

## ⚠️ Limitations

* Precision and recall are moderate, so scores should support decisions, not make them
* The split is random, while the campaigns ran over time
* `unknown` values are filled before the train/test split
* SMOTE creates fractional values in one hot columns
* Hyperparameters were set manually

## 📚 Reference

Moro, S., Cortez, P., & Rita, P. (2014). *A data-driven approach to predict the success of bank telemarketing.* Decision Support Systems, 62, 22-31.

## 👤 Author

**K. Akash**, B.Tech in Computer Science and Engineering
[GitHub](https://github.com/kakashsunny)

⭐ **Found this useful? Give it a star.** Suggestions are welcome through issues.
