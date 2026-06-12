import os
import argparse
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend to prevent Tkinter threading errors
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import mlflow
import mlflow.sklearn

def train_baseline(random_state, n_estimators):
    # Check if run is started by mlflow run CLI
    is_mlflow_run = "MLFLOW_RUN_ID" in os.environ
    
    if not is_mlflow_run:
        mlflow.set_experiment("Telco Churn Prediction - himbarbuana")
        mlflow.start_run(run_name="RandomForest_CI_Retrain")
    
    # Enable autolog
    mlflow.sklearn.autolog()
    
    print("Membaca dataset preprocessed...")
    try:
        df = pd.read_csv("telco_customer_churn_preprocessing.csv")
    except FileNotFoundError:
        df = pd.read_csv("telco_customer_churn_preprocessing")
    
    # Pisahkan X dan y
    X = df.drop(columns=["Churn"])
    y = df["Churn"]
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )
    
    print(f"Memulai training model dengan random_state={random_state}, n_estimators={n_estimators}...")
    
    try:
        model = RandomForestClassifier(random_state=random_state, n_estimators=n_estimators)
        model.fit(X_train, y_train)
        
        # Save model locally to 'model' directory so mlflow models build-docker can find it
        import shutil
        if os.path.exists("model"):
            shutil.rmtree("model")
        mlflow.sklearn.save_model(model, "model")
        
        # Evaluasi
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        print(f"Akurasi Model: {acc:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))
    finally:
        if not is_mlflow_run:
            mlflow.end_run()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--random_state", type=int, default=42)
    parser.add_argument("--n_estimators", type=int, default=100)
    args = parser.parse_args()
    
    train_baseline(args.random_state, args.n_estimators)
