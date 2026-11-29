# Question 2 – Linear Regression and Logistic Regression

## 📌 Project Overview

This project demonstrates the implementation of two Machine Learning algorithms: **Linear Regression** and **Logistic Regression** using Python and Scikit-learn.

The Students Performance in Exams dataset is used to predict students' mathematics scores and classify their performance into Pass or Fail categories.

## 🎯 Aim

To implement Linear Regression and Logistic Regression models using Python and Machine Learning libraries, generate predictions, evaluate model performance, and present the results using suitable tables and visualisations.

## 📊 Dataset Information

- **Dataset:** Students Performance in Exams
- **Domain:** Education
- **Total Records:** 1,000
- **Total Attributes:** 8
- **Numerical Attributes:** 3
- **Categorical Attributes:** 5

### Dataset Attributes

| Attribute | Data Type |
|---|---|
| Gender | Categorical |
| Race/Ethnicity | Categorical |
| Parental Level of Education | Categorical |
| Lunch | Categorical |
| Test Preparation Course | Categorical |
| Math Score | Numerical |
| Reading Score | Numerical |
| Writing Score | Numerical |

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn

## ⚙️ Machine Learning Models

### 1. Linear Regression

Linear Regression is used to predict a continuous target variable.

**Input Variables:**
- Reading Score
- Writing Score

**Target Variable:**
- Math Score

**Training and Testing Split:**
- Training Data: 80% (800 records)
- Testing Data: 20% (200 records)

#### Performance Metrics

| Metric | Result |
|---|---:|
| Mean Absolute Error (MAE) | 7.35 |
| Mean Squared Error (MSE) | 77.24 |
| Root Mean Squared Error (RMSE) | 8.79 |
| R² Score | 0.6826 |

### 2. Logistic Regression

Logistic Regression is used to classify students into predefined categories.

**Input Variables:**
- Reading Score
- Writing Score

**Target Variable:**
- Pass or Fail

**Classification Criteria:**
- Pass = Math Score >= 50
- Fail = Math Score < 50

**Training and Testing Split:**
- Training Data: 80% (800 records)
- Testing Data: 20% (200 records)

#### Performance Metrics

| Metric | Result |
|---|---:|
| Accuracy | 88.50% |
| Pass Precision | 0.93 |
| Pass Recall | 0.94 |
| Pass F1-Score | 0.93 |
| Fail Precision | 0.58 |
| Fail Recall | 0.52 |
| Fail F1-Score | 0.55 |

### Confusion Matrix

| Actual / Predicted | Fail | Pass |
|---|---:|---:|
| Fail | 14 | 13 |
| Pass | 10 | 163 |

## 🔄 Data Preprocessing

1. Imported the dataset using Pandas.
2. Identified numerical input features and target variables.
3. Checked for missing values.
4. Created a binary Pass/Fail target for Logistic Regression.
5. Split the dataset into training and testing sets.
6. Applied StandardScaler to Logistic Regression input features.

No missing values were found in the selected input attributes.

## 📈 Model Performance Comparison

| Model | Evaluation Metric | Performance |
|---|---|---:|
| Linear Regression | R² Score | 0.6826 |
| Logistic Regression | Accuracy | 88.50% |

**Observation:** Linear Regression explains approximately 68.26% of the variation in the test-set mathematics scores. Logistic Regression achieved 88.50% accuracy, with stronger classification performance for Pass students than Fail students.

## 📊 Visualisations

The project generates the following visualisations:

1. **Linear_Regression_Predictions.png** – Compares actual and predicted mathematics scores.
2. **Logistic_Regression_Confusion_Matrix.png** – Displays the classification performance using a confusion matrix heatmap.

## 📁 Project Structure

```text
Question_2_Regression_Classification/
│
├── question2.py
├── StudentsPerformance.csv
├── README.md
│
├── Linear_Regression_Predictions.png
├── Logistic_Regression_Confusion_Matrix.png
│
├── Model_Performance_Comparison.csv
├── Linear_Regression_Results.csv
└── Logistic_Regression_Results.csv
```

## 🚀 Installation

Install the required Python libraries:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

## ▶️ How to Run

Clone the repository:

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
```

Navigate to the project directory:

```bash
cd Question_2_Regression_Classification
```

Execute the Python program:

```bash
python question2.py
```

## 📤 Output Files

- `Linear_Regression_Results.csv` – Actual and predicted mathematics scores.
- `Logistic_Regression_Results.csv` – Actual and predicted Pass/Fail categories.
- `Model_Performance_Comparison.csv` – Model performance comparison.
- `Linear_Regression_Predictions.png` – Linear Regression visualisation.
- `Logistic_Regression_Confusion_Matrix.png` – Logistic Regression confusion matrix.

## 🏁 Conclusion

Linear Regression and Logistic Regression models were successfully implemented using Python and Scikit-learn.

The Linear Regression model achieved an R² score of 0.6826, while the Logistic Regression model achieved an accuracy of 88.50%.

The project demonstrates the application of regression for continuous value prediction and classification for predefined categories.

Thus, the implementation, training, prediction, and evaluation of Linear Regression and Logistic Regression models were completed successfully.

---

**Project:** Python and Machine Learning Practical – Question 2

**Language:** Python
