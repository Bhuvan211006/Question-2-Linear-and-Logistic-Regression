# Question 2 – Linear Regression and Logistic Regression

## Project Overview

This project demonstrates the implementation of two Machine Learning algorithms: Linear Regression and Logistic Regression using Python and Scikit-learn.

The Students Performance in Exams dataset is used to predict students' mathematics scores and classify their performance into Pass or Fail categories.

## Aim

To implement Linear Regression and Logistic Regression models using Python and Machine Learning libraries, evaluate their performance, and visualise the results.

## Dataset Details

- **Dataset:** Students Performance in Exams
- **Domain:** Education
- **Source file:** `StudentsPerformance.csv`
- **Total Records:** 1,000
- **Total Attributes:** 8

### Dataset Attributes

| Attribute | Data Type |
|---|---|
| gender | Categorical |
| race/ethnicity | Categorical |
| parental level of education | Categorical |
| lunch | Categorical |
| test preparation course | Categorical |
| math score | Numerical |
| reading score | Numerical |
| writing score | Numerical |

## Machine Learning Models

### 1. Linear Regression

- Input variables: Reading Score and Writing Score
- Target variable: Math Score
- Training data: 80%
- Testing data: 20%

**Performance Results:**

| Metric | Result |
|---|---:|
| Mean Absolute Error (MAE) | 7.35 |
| Mean Squared Error (MSE) | 77.24 |
| Root Mean Squared Error (RMSE) | 8.79 |
| R² Score | 0.6826 |

### 2. Logistic Regression

- Input variables: Reading Score and Writing Score
- Target variable: Pass or Fail
- Pass: Math Score >= 50
- Fail: Math Score < 50
- Training data: 80%
- Testing data: 20%

**Performance Results:**

| Metric | Result |
|---|---:|
| Accuracy | 88.50% |
| Pass Precision | 0.93 |
| Pass Recall | 0.94 |
| Pass F1-Score | 0.93 |
| Fail Precision | 0.58 |
| Fail Recall | 0.52 |
| Fail F1-Score | 0.55 |

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn

## Data Preprocessing

1. Imported the dataset using Pandas.
2. Identified numerical input and target variables.
3. Checked for missing values.
4. Created a binary Pass/Fail target for Logistic Regression.
5. Split the dataset into training and testing sets.
6. Applied StandardScaler to Logistic Regression input features.

No missing values were found in the selected input attributes.

## Project Structure

```text
Question_2_Regression_Classification/
│
├── StudentsPerformance.csv
├── question2.py
│
├── Linear_Regression_Predictions.png
├── Logistic_Regression_Confusion_Matrix.png
│
├── Model_Performance_Comparison.csv
├── Linear_Regression_Results.csv
├── Logistic_Regression_Results.csv
│
└── README.md
```

## Installation

Install the required libraries:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

## Execution

Run the Python program:

```bash
python question2.py
```

## Visualisations

The project generates two visualisations:

1. `Linear_Regression_Predictions.png` – Compares actual and predicted mathematics scores.
2. `Logistic_Regression_Confusion_Matrix.png` – Displays the classification results.

## Output Files

- `Model_Performance_Comparison.csv`
- `Linear_Regression_Results.csv`
- `Logistic_Regression_Results.csv`

## Conclusion

Both Linear Regression and Logistic Regression models were successfully implemented using Python and Scikit-learn.

The Linear Regression model achieved an R² score of 0.6826, while the Logistic Regression model achieved an accuracy of 88.50%.

The results demonstrate the use of regression for predicting continuous values and classification for predicting predefined categories.

**Thus, the implementation and evaluation of Linear Regression and Logistic Regression models were completed successfully.**