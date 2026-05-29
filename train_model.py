import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import (
    train_test_split,
    RandomizedSearchCV
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    roc_auc_score
)

# Load Dataset
df = pd.read_csv(
    "dataset/WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

# Drop ID
df.drop("customerID", axis=1, inplace=True)

# Fix TotalCharges
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

df["TotalCharges"] = df["TotalCharges"].fillna(
    df["TotalCharges"].median()
)

# Encoding
encoders = {}

for col in df.select_dtypes(include="object").columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    encoders[col] = le

X = df.drop("Churn", axis=1)
y = df["Churn"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

# Random Forest
rf = RandomForestClassifier(
    random_state=42
)

# Hyperparameter Tuning
param_grid = {
    "n_estimators": [100, 200, 300],
    "max_depth": [10, 20, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4]
}

search = RandomizedSearchCV(
    rf,
    param_distributions=param_grid,
    n_iter=10,
    cv=5,
    random_state=42,
    n_jobs=-1
)

search.fit(X_train, y_train)

best_model = search.best_estimator_

# Predictions
pred = best_model.predict(X_test)
prob = best_model.predict_proba(X_test)[:, 1]

print("Accuracy")
print(accuracy_score(y_test, pred))

print("\nROC AUC")
print(roc_auc_score(y_test, prob))

print("\nClassification Report")
print(classification_report(y_test, pred))

print("\nBest Parameters")
print(search.best_params_)

# Feature Importance
importance = pd.Series(
    best_model.feature_importances_,
    index=X.columns
)

importance.sort_values(
    ascending=False
).head(10).plot(kind="bar")

plt.tight_layout()
plt.savefig("feature_importance.png")

# Save
joblib.dump(
    best_model,
    "model/random_forest_model.pkl"
)

joblib.dump(
    encoders,
    "model/encoders.pkl"
)

print("\nModel Saved Successfully")