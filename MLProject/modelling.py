import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

import mlflow
import mlflow.sklearn


# Mengaktifkan autolog MLflow
mlflow.autolog()


# Load dataset hasil preprocessing
df = pd.read_csv("bank_customer_churn_preprocessing.csv")


# Memisahkan feature dan target
X = df.drop("churn", axis=1)
y = df["churn"]


# Split data train dan test
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# Memulai MLflow run
with mlflow.start_run():

    # Membuat model
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    # Training model
    model.fit(X_train, y_train)

    # Prediksi
    y_pred = model.predict(X_test)

    # Evaluasi model
    accuracy = accuracy_score(y_test, y_pred)

    print("Accuracy:", accuracy)