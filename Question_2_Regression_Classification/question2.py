
# ==============================================
# QUESTION 2
# LINEAR REGRESSION AND LOGISTIC REGRESSION
# ==============================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    confusion_matrix,
    classification_report
)

# ==============================================
# STEP 1: IMPORT DATASET
# ==============================================

print("\n========== DATASET IMPORT ==========")

df = pd.read_csv("StudentsPerformance.csv")

print("Dataset imported successfully!")
print("Dataset Shape:", df.shape)

print("\nFirst 5 Records:")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nStatistical Description:")
print(df.describe())

# ==============================================
# STEP 2: DATA PREPROCESSING
# ==============================================

print("\n========== DATA PREPROCESSING ==========")

# Select numerical input attributes
X = df[["reading score", "writing score"]].copy()

# Continuous target variable for Linear Regression
y_linear = df["math score"].copy()

# Binary target variable for Logistic Regression
# Pass = 1 (Math score >= 50)
# Fail = 0 (Math score < 50)
y_logistic = (df["math score"] >= 50).astype(int)

print("Input Variables:")
print(X.head())

print("\nLinear Regression Target:")
print(y_linear.head())

print("\nLogistic Regression Target:")
print(y_logistic.head())

print("\nMissing Values:")
print(X.isnull().sum())

# ==============================================
# END OF INITIAL SECTION
# ==============================================

# ==============================================
# STEP 3: TRAIN-TEST SPLIT
# ==============================================

print("\n========== TRAIN-TEST SPLIT ==========")

# Split data into 80% training and 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_linear,
    test_size=0.2,
    random_state=42
)

print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))

# ==============================================
# STEP 4: LINEAR REGRESSION
# ==============================================

print("\n========== LINEAR REGRESSION ==========")

# Create model
linear_model = LinearRegression()

# Train model
linear_model.fit(X_train, y_train)

# Generate predictions
linear_predictions = linear_model.predict(X_test)

# Evaluate model
mae = mean_absolute_error(y_test, linear_predictions)
mse = mean_squared_error(y_test, linear_predictions)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, linear_predictions)

print("Linear Regression Model Trained Successfully!")

print("\nPerformance Metrics:")
print("Mean Absolute Error (MAE):", round(mae, 2))
print("Mean Squared Error (MSE):", round(mse, 2))
print("Root Mean Squared Error (RMSE):", round(rmse, 2))
print("R2 Score:", round(r2, 4))

# Display actual vs predicted values
linear_results = pd.DataFrame({
    "Actual Math Score": y_test.values,
    "Predicted Math Score": np.round(linear_predictions, 2)
})

print("\nActual vs Predicted Values:")
print(linear_results.head(10))

# ==============================================
# STEP 5: LOGISTIC REGRESSION
# ==============================================

print("\n========== LOGISTIC REGRESSION ==========")

# Split data into training and testing sets
X_train_log, X_test_log, y_train_log, y_test_log = train_test_split(
    X,
    y_logistic,
    test_size=0.2,
    random_state=42,
    stratify=y_logistic
)

print("Training Records:", len(X_train_log))
print("Testing Records:", len(X_test_log))

# Feature scaling
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train_log)
X_test_scaled = scaler.transform(X_test_log)

# Create Logistic Regression model
logistic_model = LogisticRegression(max_iter=1000)

# Train model
logistic_model.fit(X_train_scaled, y_train_log)

# Generate predictions
logistic_predictions = logistic_model.predict(X_test_scaled)

# Evaluate model
accuracy = accuracy_score(y_test_log, logistic_predictions)

cm = confusion_matrix(y_test_log, logistic_predictions)

print("\nLogistic Regression Model Trained Successfully!")

print("\nPerformance Metrics:")
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(classification_report(
    y_test_log,
    logistic_predictions,
    target_names=["Fail", "Pass"]
))

# Display actual vs predicted results
logistic_results = pd.DataFrame({
    "Actual Result": y_test_log.map({0: "Fail", 1: "Pass"}).values,
    "Predicted Result": pd.Series(logistic_predictions).map(
        {0: "Fail", 1: "Pass"}
    ).values
})

print("\nActual vs Predicted Classification:")
print(logistic_results.head(10))

# ==============================================
# STEP 6: RESULTS TABLE AND VISUALISATIONS
# ==============================================

print("\n========== RESULTS AND VISUALISATIONS ==========")

# 1. LINEAR REGRESSION GRAPH

plt.figure(figsize=(8, 5))

plt.scatter(
    y_test,
    linear_predictions,
    alpha=0.7
)

plt.plot(
    [0, 100],
    [0, 100],
    linestyle="--"
)

plt.xlabel("Actual Math Scores")
plt.ylabel("Predicted Math Scores")
plt.title("Linear Regression: Actual vs Predicted")
plt.grid(True)

plt.tight_layout()
plt.savefig("Linear_Regression_Predictions.png")
plt.show()
plt.close()


# 2. LOGISTIC REGRESSION CONFUSION MATRIX

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Fail", "Pass"],
    yticklabels=["Fail", "Pass"]
)

plt.xlabel("Predicted Result")
plt.ylabel("Actual Result")
plt.title("Logistic Regression Confusion Matrix")

plt.tight_layout()
plt.savefig("Logistic_Regression_Confusion_Matrix.png")
plt.show()
plt.close()


# 3. MODEL PERFORMANCE COMPARISON TABLE

comparison = pd.DataFrame({
    "Model": [
        "Linear Regression",
        "Logistic Regression"
    ],
    "Evaluation Metric": [
        "R2 Score",
        "Accuracy"
    ],
    "Performance": [
        round(r2, 4),
        round(accuracy * 100, 2)
    ]
})

print("\nModel Performance Comparison:")
print(comparison.to_string(index=False))

comparison.to_csv(
    "Model_Performance_Comparison.csv",
    index=False
)


# 4. EXPORT PREDICTION RESULTS

linear_results.to_csv(
    "Linear_Regression_Results.csv",
    index=False
)

logistic_results.to_csv(
    "Logistic_Regression_Results.csv",
    index=False
)

print("\nAll result files exported successfully!")


# ==============================================
# FINAL STATUS
# ==============================================

print("\n========== QUESTION 2 COMPLETED ==========")
print("Linear Regression: SUCCESS")
print("Logistic Regression: SUCCESS")
print("Performance Evaluation: SUCCESS")
print("Visualisations: SUCCESS")
print("Result Export: SUCCESS")
