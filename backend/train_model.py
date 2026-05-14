import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import os

def train():
    print("Downloading dataset from Kaggle...")
    import kagglehub
    import glob
    path = kagglehub.dataset_download("fedesoriano/air-quality-data-set")
    print(f"Path to dataset files: {path}")
    
    # Find the CSV file in the downloaded path
    csv_files = glob.glob(os.path.join(path, "*.csv"))
    if not csv_files:
        print(f"Error: No CSV file found in downloaded path {path}.")
        return
        
    dataset_path = csv_files[0]
    print(f"Loading dataset: {dataset_path}")
    
    # This specific dataset uses ';' as separator
    df = pd.read_csv(dataset_path, sep=';', decimal=',')
    
    # Clean up empty columns at the end
    df = df.dropna(axis=1, how='all')
    df = df.dropna(axis=0, how='all')
    
    # Missing values in this dataset are denoted by -200
    df = df.replace(-200, np.nan)
    df = df.dropna()
    
    # Standardize column names to lowercase
    df.columns = [col.lower().strip() for col in df.columns]

    # For this dataset, let's predict CO(GT) based on other sensor readings and weather
    target_col = 'co(gt)'
    
    # Features we want to use
    potential_features = ['pt08.s1(co)', 'nmhc(gt)', 'c6h6(gt)', 'pt08.s2(nmhc)', 'nox(gt)', 'pt08.s3(nox)', 'no2(gt)', 'pt08.s4(no2)', 'pt08.s5(o3)', 't', 'rh', 'ah']
    
    actual_features = [col for col in potential_features if col in df.columns]
    
    if not actual_features or target_col not in df.columns:
        print("Error: Could not find expected features or target in the dataset.")
        return
        
    print(f"Using features: {actual_features}")
    print(f"Target: {target_col}")

    X = df[actual_features]
    y = df[target_col]

    print(f"Training on {len(X)} samples...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train a Random Forest model
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Evaluate
    predictions = model.predict(X_test)
    mse = mean_squared_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    print(f"\nModel Training Complete!")
    print(f"Mean Squared Error: {mse:.2f}")
    print(f"R-squared Score: {r2:.2f}")

    # Save the model and the feature list so the API knows what to expect
    model_artifact = {
        'model': model,
        'features': actual_features
    }
    joblib.dump(model_artifact, "model.joblib")
    print("\nModel saved successfully to 'model.joblib'")

if __name__ == "__main__":
    train()
