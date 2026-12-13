
import pandas as pd
import joblib
import mlflow

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score,
    f1_score
)


# 1. Load dataset
data = pd.read_csv("data/bike_demand_sample_100.csv")

print(data.head())
print(data.info())
print(data.isnull().sum())


# 2. Separate features and target
X = data.drop(columns=["demand_level"])
y = data["demand_level"]


# 3. Identify numerical and categorical columns
numeric_features = X.select_dtypes(
    include=["number"]
).columns

categorical_features = X.select_dtypes(
    exclude=["number"]
).columns


# 4. Create preprocessing pipelines
numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])


# 5. Combine preprocessing
preprocessor = ColumnTransformer([
    ("numeric", numeric_transformer, numeric_features),
    ("categorical", categorical_transformer, categorical_features)
])


# 6. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

mlflow.set_experiment("Bike Demand Prediction")

# Create classifier
classifier = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Create complete pipeline
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", classifier)
])

# Select MLflow experiment
mlflow.set_experiment("Bike Demand Prediction")

# Start MLflow run
with mlflow.start_run():

    # Log parameters
    mlflow.log_param("algorithm", "RandomForest")
    mlflow.log_param("n_estimators", 100)
    mlflow.log_param("random_state", 42)

    # Train model
    model.fit(X_train, y_train)

    # Predictions
    y_pred = model.predict(X_test)

    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)

    print("Accuracy:", accuracy)

    # Log metric
    mlflow.log_metric("accuracy", accuracy)

    # Save model locally as before
    joblib.dump(model, "bike_demand_model.pkl")

print("MLflow tracking completed!")
