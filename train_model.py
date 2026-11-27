import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.model_selection import StratifiedKFold, cross_validate

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report

from xgboost import XGBClassifier
from catboost import CatBoostClassifier

# Load dataset
df = pd.read_csv("hospital_dataset.csv")

# Convert text categories into numbers
df["sex"] = df["sex"].map({"Male": 1, "Female": 0})
df["smoker"] = df["smoker"].map({"Yes": 1, "No": 0})
df["diabetes"] = df["diabetes"].map({"Yes": 1, "No": 0})
df["family_history"] = df["family_history"].map({"Yes": 1, "No": 0})

# Separate features and target
X = df.drop("heart_disease", axis=1)
y = df["heart_disease"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Define models
models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000))
    ]),

    "Decision Tree": DecisionTreeClassifier(random_state=42),

    "Random Forest": RandomForestClassifier(
        n_estimators=200, random_state=42
    ),

    "Extra Trees": ExtraTreesClassifier(
        n_estimators=200, random_state=42
    ),

    "Gradient Boosting": GradientBoostingClassifier(random_state=42),

    "SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC())
    ]),

    "XGBoost": XGBClassifier(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.05,
        eval_metric="logloss",
        random_state=42
    ),

    "CatBoost": CatBoostClassifier(
        iterations=200,
        depth=5,
        learning_rate=0.05,
        verbose=False,
        random_seed=42
    )
}

# Train and evaluate models
results = []

for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    macro_f1 = f1_score(y_test, predictions, average="macro")
    positive_f1 = f1_score(y_test, predictions, pos_label=1)

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Macro F1": macro_f1,
        "Positive F1": positive_f1
    })

    print("\nMODEL:", name)
    print("Accuracy:", round(accuracy, 4))
    print("Macro F1:", round(macro_f1, 4))
    print(classification_report(y_test, predictions, zero_division=0))

# Display model comparison
results_df = pd.DataFrame(results)
results_df = results_df.sort_values(by="Macro F1", ascending=False)

print("\nFINAL MODEL COMPARISON")
print(results_df.to_string(index=False))
# Cross-validation for CatBoost
catboost_model = CatBoostClassifier(
    iterations=200,
    depth=5,
    learning_rate=0.05,
    verbose=False,
    random_seed=42
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

scores = cross_validate(
    catboost_model,
    X,
    y,
    cv=cv,
    scoring=["accuracy", "f1_macro"]
)

print("\nCATBOOST 5-FOLD CROSS-VALIDATION")
print("Average Accuracy:", scores["test_accuracy"].mean())
print("Average Macro F1:", scores["test_f1_macro"].mean())

from sklearn.feature_selection import mutual_info_classif

# Check how informative each feature is about heart disease
importance = mutual_info_classif(X, y, random_state=42)

feature_results = pd.DataFrame({
    "Feature": X.columns,
    "Information Score": importance
})

feature_results = feature_results.sort_values(
    by="Information Score", ascending=False
)

print("\nFEATURE INFORMATION CHECK")
print(feature_results.to_string(index=False))
# Train and save the final model
# Train and save the final model
final_model = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000))
])

final_model.fit(X, y)
joblib.dump(final_model, "heart_disease_model.joblib")

print("\nModel saved successfully!")