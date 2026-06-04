# Income classification using machine learning

## Project overview

This project predicts whether a person’s income is likely to be **<=50K** or **>50K** using demographic, education, work, social, and financial attributes.
The project was built as an end-to-end supervised machine learning classification project using the **Income Classification dataset from Kaggle**.

After comparing multiple supervised classification models, checking overfitting, applying tuning, and validating shortlisted models with cross-validation, the **XGBoost Classifier** was selected as the final model.

The final model achieved the following performance:

| Metric | Value |
|---|---:|
| Test accuracy | 83.87% |
| Precision for >50K class | 61.46% |
| Recall for >50K class | 88.58% |
| F1-score for >50K class | 72.57% |
| Mean CV F1-score | 71.05% |

XGBoost was selected because it provided the best balance between test accuracy, recall, F1-score, cross-validation performance, and generalization stability.

---

## Project objective

The objective is to build a supervised machine learning classification model that predicts income category based on individual profile attributes.

The target variable is:

```text
income
```

The two target classes are:

```
<=50K
>50K
```

Since the target has two categories, this is a binary classification problem.

---

## Dataset

Dataset source: https://www.kaggle.com/datasets/lodetomasi1995/income-classification/data

The raw dataset contains:
| Item          |                            Value |
| ------------- | -------------------------------: |
| Rows          |                           32,561 |
| Columns       |                               15 |
| Target column |                           income |
| Problem type  | Supervised binary classification |

---
## Assignment coverage

| Assignment requirement           | Covered in project                                                                                                            |
| -------------------------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| Load dataset                     | Loaded the Income Classification dataset using Pandas                                                                         |
| Perform EDA and visualizations   | Checked structure, data types, missing values, target distribution, skewness, outliers, and feature relationships with income |
| Check distributions and skewness | Checked numerical feature distributions and skewness                                                                          |
| Transformation decision          | Applied `log1p` transformation to `capital-gain` and `capital-loss`                                                           |
| Check/treat outliers             | Checked outliers using IQR method and retained valid real-world outliers                                                      |
| Feature scaling                  | Applied `StandardScaler` after train-test split for scale-sensitive models                                                    |
| Build ML models                  | Trained multiple supervised ML classification models                                                                          |
| Check overfitting                | Compared train and test accuracy and calculated train-test gap                                                                |
| Treat overfitting                | Tuned Decision Tree, Random Forest, and KNN                                                                                   |
| Compare supervised ML algorithms | Compared Decision Tree, Random Forest, Logistic Regression, SVM, KNN, Naive Bayes, and XGBoost                                |
| Final model selection            | Selected XGBoost based on F1-score, recall, test accuracy, train-test gap, and cross-validation performance                   |
| Deployment                       | Built a Streamlit app for income classification prediction                                                                    |


---
## Data understanding

The dataset contains individual-level attributes such as:

- Age
- Workclass
- Education
- Marital status
- Occupation
- Relationship
- Race
- Sex
- Capital gain
- Capital loss
- Hours per week
- Native country
- Income category

The target variable is imbalanced.

### Raw target distribution

| Income class | Count | Percentage |
|---|---:|---:|
| <=50K | 24,720 | 75.92% |
| >50K | 7,841 | 24.08% |

Because of this imbalance, model evaluation does not rely only on accuracy. Precision, recall, F1-score, confusion matrix, and cross-validation are also used.

---
## Data cleaning summary

The following cleaning steps were performed:

| Step                       | Action                                                                                  |
| -------------------------- | --------------------------------------------------------------------------------------- |
| Column cleanup             | Removed extra spaces from column names                                                  |
| Hidden missing values      | Replaced `?` values with missing values                                                 |
| Duplicate records          | Removed 24 duplicate rows                                                               |
| Cleaned dataset size       | Reduced from 32,561 rows to 32,537 rows                                                 |
| Missing categorical values | Filled missing values in `workclass`, `occupation`, and `native-country` with `Unknown` |
| Target                     | Kept target column unchanged until X/y split                                            |

After basic cleaning, the dataset contains:
| Item    |  Value |
| ------- | -----: |
| Rows    | 32,537 |
| Columns |     15 |

After removing duplicate records, the cleaned dataset used for modeling contains:

| Income class | Count | Percentage |
|---|---:|---:|
| <=50K | 24,698 | 75.91% |
| >50K | 7,839 | 24.09% |

---
## Exploratory data analysis summary

Key findings from EDA:

- The dataset is imbalanced, with around 75.91% records in the <=50K class and 24.09% records in the >50K class.
- Hidden missing values were found in:
  - workclass
  - occupation
  - native-country
- capital-gain and capital-loss are highly positively skewed.
- hours-per-week has several outliers, but these may represent valid working-hour patterns.
- education and education-num represent similar information, so education was dropped and education-num was retained.
- fnlwgt was dropped because it is a census weighting column and did not show a strong direct relationship with the target.
- native-country was highly dominated by United States, so it was grouped into broader categories.

---
## Feature engineering and preprocessing

The following preprocessing decisions were applied:
| Area                              | Decision                                             |
| --------------------------------- | ---------------------------------------------------- |
| Missing categorical values        | Filled with `Unknown`                                |
| `capital-gain`                    | Transformed using `log1p`                            |
| `capital-loss`                    | Transformed using `log1p`                            |
| `native-country`                  | Grouped into `United-States`, `Other`, and `Unknown` |
| `education`                       | Dropped because it overlaps with `education-num`     |
| `fnlwgt`                          | Dropped because it is a census weight column         |
| `capital-gain` and `capital-loss` | Dropped after creating log-transformed versions      |
| Categorical encoding              | Applied one-hot encoding using `pd.get_dummies()`    |
| Feature scaling                   | Applied `StandardScaler` after train-test split      |
| Target encoding                   | Encoded `<=50K` as `0` and `>50K` as `1`             |

The final prepared modeling dataset contains:
| Item                           |  Value |
| ------------------------------ | -----: |
| Rows                           | 32,537 |
| Input features before encoding |     12 |
| Encoded features               |     45 |

---
## Models trained
The following supervised classification models were trained and compared:

- Decision Tree Classifier
- Random Forest Classifier
- Logistic Regression
- SVM LinearSVC
- K-Nearest Neighbors
- Gaussian Naive Bayes
- XGBoost Classifier

---
## Baseline model performance

| Model               | Train accuracy | Test accuracy | Precision | Recall | F1-score |
| ------------------- | -------------: | ------------: | --------: | -----: | -------: |
| Decision Tree       |         0.9719 |        0.8170 |    0.6099 | 0.6671 |   0.6372 |
| Random Forest       |         0.9668 |        0.8367 |    0.6367 | 0.7500 |   0.6887 |
| Logistic Regression |         0.8024 |        0.8065 |    0.5650 | 0.8565 |   0.6809 |
| SVM LinearSVC       |         0.7978 |        0.8002 |    0.5550 | 0.8622 |   0.6753 |
| KNN                 |         0.8788 |        0.8324 |    0.6619 | 0.6218 |   0.6412 |
| Naive Bayes         |         0.5615 |        0.5610 |    0.3502 | 0.9605 |   0.5132 |
| XGBoost             |         0.8406 |        0.8387 |    0.6146 | 0.8858 |   0.7257 |

---
## Overfitting check

Train and test accuracy were compared to identify overfitting.
| Model               | Train-test gap | Status           |
| ------------------- | -------------: | ---------------- |
| Decision Tree       |         0.1549 | High overfitting |
| Random Forest       |         0.1301 | High overfitting |
| KNN                 |         0.0464 | Mild overfitting |
| XGBoost             |         0.0019 | Stable           |
| Logistic Regression |        -0.0041 | Stable           |
| SVM LinearSVC       |        -0.0024 | Stable           |
| Naive Bayes         |         0.0005 | Stable but weak  |

Decision Tree, Random Forest, and KNN were tuned to reduce overfitting.

---
## Tuned model performance

| Model               | Train accuracy | Test accuracy | Precision | Recall | F1-score |
| ------------------- | -------------: | ------------: | --------: | -----: | -------: |
| Tuned Decision Tree |         0.8025 |        0.8016 |    0.5555 | 0.8839 |   0.6823 |
| Tuned Random Forest |         0.8031 |        0.8026 |    0.5557 | 0.8999 |   0.6871 |
| Tuned KNN           |         0.8601 |        0.8479 |    0.6950 | 0.6569 |   0.6754 |

---
## Cross-validation

Cross-validation was performed on shortlisted models using 3-fold Stratified K-Fold validation.
F1-score was used as the main cross-validation metric because the dataset is imbalanced.

| Model               | CV F1 scores             | Mean CV F1-score | CV F1 std |
| ------------------- | ------------------------ | ---------------: | --------: |
| XGBoost             | [0.7109, 0.7224, 0.6983] |           0.7105 |    0.0098 |
| Tuned Random Forest | [0.6727, 0.6822, 0.6667] |           0.6738 |    0.0063 |
| Tuned Decision Tree | [0.6681, 0.6726, 0.6672] |           0.6693 |    0.0024 |
| Logistic Regression | [0.6700, 0.6747, 0.6625] |           0.6691 |    0.0050 |
| Tuned KNN           | [0.6604, 0.6574, 0.6468] |           0.6549 |    0.0059 |

XGBoost achieved the highest mean cross-validation F1-score.

---
## Final model selection

XGBoost Classifier was selected as the final model.

Reasons for selecting XGBoost:

It achieved the highest test F1-score of 72.57%.
It achieved strong recall of 88.58%, which is important because >50K is the minority class.
It had a very small train-test gap of 0.19%, indicating stable generalization.
It achieved the highest mean cross-validation F1-score of 71.05%.
It provided the best overall balance between accuracy, recall, F1-score, and generalization.

Final selected model:
```
XGBoost Classifier
```

---
## Final model performance

| Metric           |  Value |
| ---------------- | -----: |
| Train accuracy   | 0.8406 |
| Test accuracy    | 0.8387 |
| Precision        | 0.6146 |
| Recall           | 0.8858 |
| F1-score         | 0.7257 |
| Mean CV F1-score | 0.7105 |
| Train-test gap   | 0.0019 |

---
## Streamlit app
A Streamlit app was created for user-facing prediction.

The app allows users to enter inputs across three sections:

Personal and social profile
Education and work profile
Financial indicators

The app then predicts whether the person is likely to belong to:
```
<=50K

or

>50K
```

The app also shows:

- Input preview before prediction
- Predicted income level
- Probability of <=50K
- Probability of >50K
- Prediction insights

View the streamlit app here: [Link ](https://income-classification-prediction.streamlit.app/)

---
## Tech stack

Python
NumPy
Pandas
Matplotlib
Seaborn
Scikit-learn
XGBoost
Streamlit
Joblib

---
## Important notes
- This is a learning project based on a historical dataset.
- The model output should be interpreted as a machine learning estimate, not as a real-world income judgment.
- The dataset contains demographic and social attributes, so results should be interpreted carefully and responsibly.
- Since the target variable is imbalanced, F1-score and recall were considered more important than accuracy alone.
- XGBoost was selected because it provided the best balance between performance and generalization.

---


