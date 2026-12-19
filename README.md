# Student Placement Prediction using Logistic Regression

A machine learning project that predicts whether a student will be placed (`1`) or not placed (`0`) based on academic performance, technical skills, internships, projects, and background attributes using a **scikit-learn Logistic Regression pipeline**.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Dataset Overview](#dataset-overview)
- [Project Workflow](#project-workflow)
- [Exploratory Data Analysis (EDA)](#exploratory-data-analysis-eda)
- [Preprocessing & Model Pipeline](#preprocessing--model-pipeline)
- [Model Evaluation & Results](#model-evaluation--results)
- [Sample Prediction](#sample-prediction)
- [Tech Stack](#tech-stack)
- [Getting Started](#getting-started)
- [Project Structure](#project-structure)
- [Key Observations & Limitations](#key-observations--limitations)
- [Future Improvements](#future-improvements)

---

## Project Overview

Campus placement depends on a combination of academic scores, technical ability, practical experience, and soft skills. This project builds an end-to-end **binary classification** workflow in Python that:

- Explores and visualizes student placement patterns.
- Handles missing values and mixed data types without data leakage using `ColumnTransformer` and `Pipeline`.
- Addresses class imbalance using `class_weight='balanced'` and stratified train-test splitting.
- Evaluates model performance with Accuracy, Precision, Recall, F1-Score, Confusion Matrix, and ROC-AUC.
- Compares an unweighted (normal) Logistic Regression baseline against a class-balanced Logistic Regression model.
- Demonstrates predicting placement status and probability for a new student profile.

> **Target Variable:** `placed` (`0` = Not Placed, `1` = Placed)

---

## Dataset Overview

- **File:** `student_placement_train.csv`
- **Rows:** 8,000 students
- **Columns:** 28 total (`student_id` identifier dropped, 26 input features, 1 target column `placed`)
- **Duplicate Records:** 0
- **Missing Values:** 2,178 missing cells across 11 numerical columns (handled via median imputation)

### Class Distribution

| Class | Meaning | Count | Percentage |
| :---: | :--- | :---: | :---: |
| `0` | Not Placed | 6,370 | 79.625% |
| `1` | Placed | 1,630 | 20.375% |

### Features Used (26)

- **Numerical Features (24):**
  - *Academics:* `age`, `cgpa`, `attendance_percentage`, `backlogs`
  - *Scores:* `coding_score`, `aptitude_score`, `communication_score`, `technical_score`, `coding_platform_score`, `linkedin_score`, `resume_score`, `soft_skills_score`, `leadership_score`, `extracurricular_score`, `mock_interview_score`
  - *Experience & Activities:* `projects_count`, `major_projects`, `internships_count`, `internship_months`, `certifications_count`, `hackathons_participated`, `hackathons_won`, `github_projects`, `training_hours`
- **Categorical Features (2):**
  - `gender` (`Male`, `Female`, `Other`)
  - `preferred_domain` (`Software Development`, `Data Science`, `AI/ML`, `Business Analytics`, `Cloud Computing`, `Cyber Security`)
- **Dropped Column:**
  - `student_id` (unique identifier with no predictive value)

### Missing Value Summary

| Column | Missing Count |
| :--- | :---: |
| `linkedin_score` | 315 |
| `mock_interview_score` | 295 |
| `training_hours` | 241 |
| `internship_months` | 238 |
| `attendance_percentage` | 206 |
| `resume_score` | 189 |
| `soft_skills_score` | 154 |
| `communication_score` | 149 |
| `coding_score` | 141 |
| `technical_score` | 131 |
| `aptitude_score` | 119 |

---

## Project Workflow

1. **Problem Framing & Theory:** Linear Regression vs. Logistic Regression and sigmoid probability interpretation.
2. **Data Loading & Inspection:** Shape, schema (`info()`), summary statistics (`describe()`), numerical vs. categorical column separation.
3. **Exploratory Data Analysis (EDA):** Distributions, boxplots, domain comparisons, and correlation heatmap.
4. **Data Cleaning:** Checked duplicates (`0`), inspected missing values (`2,178`), dropped identifier column (`student_id`).
5. **Train-Test Split:** Stratified 80/20 split (`X_train`: 6,400 rows, `X_test`: 1,600 rows, `random_state=42`).
6. **Feature Preprocessing Pipeline:** Imputation, scaling, and one-hot encoding inside a `ColumnTransformer`.
7. **Model Training:** `LogisticRegression(max_iter=2000, class_weight='balanced', random_state=42)` and comparison baseline without class weights.
8. **Evaluation:** Accuracy, Classification Report, Confusion Matrix, and ROC-AUC curve.
9. **Inference:** Placement probability prediction on a sample unseen student profile.

---

## Exploratory Data Analysis (EDA)

The notebook generates the following visualizations:

- **Student Placement Distribution** (Count Plot)
- **Gender vs. Placement** (Count Plot)
- **CGPA vs. Placement** (Box Plot)
- **Coding Score vs. Placement** (Box Plot)
- **Internships Count vs. Placement** (Count Plot)
- **Preferred Domain vs. Placement** (Count Plot)
- **Numerical Feature Correlation Heatmap** (`18 × 12` annotated matrix)

---

## Preprocessing & Model Pipeline

All preprocessing is encapsulated in a scikit-learn `Pipeline` fitted **only** on the training data to prevent data leakage:

```python
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(transformers=[
    ('num', numeric_transformer, numerical_features),
    ('cat', categorical_transformer, categorical_features)
])

model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(
        max_iter=2000,
        class_weight='balanced',
        random_state=42
    ))
])
```

- **Why `stratify=y`?** Preserves the 79.625% / 20.375% class ratio in both train and test splits.
- **Why `class_weight='balanced'`?** Penalizes misclassifications of the minority class (`Placed`) more heavily during training.
- **Why `handle_unknown='ignore'`?** Ensures safe inference if unseen categories appear at test/prediction time.

---

## Model Evaluation & Results

Evaluated on the stratified test set (**1,600 students**: `1,274` Not Placed, `326` Placed).

### Model Comparison (Default Threshold = `0.50`)

| Model | Accuracy | Class `0` Precision | Class `0` Recall | Class `0` F1 | Class `1` Precision | Class `1` Recall | Class `1` F1 | Macro F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Normal Logistic Regression** | **0.80** | 0.80 | 1.00 | 0.89 | 0.00 | 0.00 | 0.00 | 0.44 |
| **Balanced Logistic Regression** | **0.52** | 0.79 | 0.54 | 0.64 | 0.20 | 0.45 | 0.28 | 0.46 |

### Additional Balanced Model Metrics

- **ROC-AUC Score:** `0.4898`
- **Intercept:** `0.0320`

### Custom Threshold Check (`threshold = 0.35`, Balanced Model)

Lowering the classification threshold to `0.35` shifts every test sample's predicted probability (`~0.41–0.58`) above the cutoff, resulting in:

- **Accuracy:** `0.20375` (20.38%)
- **Confusion Matrix:** `[[0, 1274], [0, 326]]`
- **Recall (`Placed`):** `1.00`, **Recall (`Not Placed`):** `0.00`

> This highlights an important practical lesson: **accuracy alone is misleading on imbalanced datasets**, and threshold tuning should always be guided by probability distributions and ROC/PR curves.

---

## Sample Prediction

Testing the trained balanced pipeline on a hypothetical strong student profile (`age=22`, `cgpa=8.5`, `backlogs=0`, `coding_score=85`, `technical_score=88`, `projects_count=5`, `internships_count=2`, `preferred_domain='Software Development'`, etc.):

```text
Placement Probability: 57.15%
Prediction: Placed
```

*(Probabilities are model estimates, not guarantees of actual placement.)*

---

## Tech Stack

- **Language:** Python 3.x
- **Data Manipulation:** `numpy`, `pandas`
- **Visualization:** `matplotlib`, `seaborn`
- **Machine Learning:** `scikit-learn` (`train_test_split`, `SimpleImputer`, `StandardScaler`, `OneHotEncoder`, `ColumnTransformer`, `Pipeline`, `LogisticRegression`, metrics)
- **Environment:** Jupyter Notebook / Google Colab

---

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>
```

### 2. Install dependencies

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

### 3. Add the dataset

Place `student_placement_train.csv` in the same directory as the notebook (the notebook loads `./student_placement_train.csv`).

### 4. Run the notebook

```bash
jupyter notebook Student_Placement_Prediction_using_Logistic_Regression.ipynb
```

Or open the `.ipynb` file directly in **Google Colab** or **VS Code** and upload `student_placement_train.csv` to the working directory.

---

## Project Structure

```text
├── Student_Placement_Prediction_using_Logistic_Regression.ipynb
├── student_placement_train.csv   # Required dataset (add locally or link source)
└── README.md
```

---

## Key Observations & Limitations

- The dataset is **imbalanced** (~79.6% Not Placed vs. ~20.4% Placed), so the default unweighted model predicts every student as `Not Placed` and still achieves 80% accuracy.
- The **ROC-AUC of ~0.49** and narrow predicted probability range indicate weak linear separability between classes in the current feature set — Logistic Regression struggles to capture non-linear or weak signals here.
- `class_weight='balanced'` improves minority-class recall from `0.00` to `0.45`, at the cost of lower overall accuracy (`0.52`).

---

## Future Improvements

- Perform **feature engineering** (e.g., interaction terms, aggregate skill index, ratios like `hackathons_won / hackathons_participated`).
- Try **non-linear models** such as Random Forest, XGBoost, LightGBM, or Gradient Boosting with cross-validation.
- Tune regularization (`C`, `penalty`) and decision thresholds using **Precision-Recall curves** and **F1 / ROC-AUC optimization**.
- Experiment with **SMOTE / oversampling** strictly inside the training folds.
- Add model persistence (`joblib`) and a simple **Streamlit** web app for interactive predictions.

---

## License

This project is for educational purpose. All rights reserved. You can view the code for learning , but please do not copy or reuse it commercially without permission.

