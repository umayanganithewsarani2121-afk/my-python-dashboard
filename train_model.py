import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
import joblib

def train_model(file_path='featured_data.csv'):
    df = pd.read_csv(file_path)
    print(f"Loading data for training: {df.shape}")
    
    # Create synthetic target variable (Extinction Risk Score 0-1)
    # According to your research paper logic
    df['Extinction_Risk'] = (
        0.35 * df['Tmax'] +
        0.25 * (1 - df['Psum']) +
        0.20 * df['Thermal_Stress'] +
        0.10 * df['High_Temp_Low_Rain'] +
        0.10 * np.random.random(len(df))
    )
    df['Extinction_Risk'] = df['Extinction_Risk'].clip(0, 1)
    
    # Select features for training
    feature_cols = [col for col in df.columns if col not in ['date', 'Extinction_Risk']]
    X = df[feature_cols]
    y = df['Extinction_Risk']
    
    print(f"Training with {X.shape[1]} features...")
    
    # Split data (Time-series aware - simple split for now)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train Random Forest Model
    model = RandomForestRegressor(
        n_estimators=100,      # Reduced for faster training (you can increase later)
        max_depth=15,
        min_samples_split=5,
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train, y_train)
    
    # Save the model
    joblib.dump(model, 'phytointel_model.pkl')
    
    print("✅ Model Training Completed Successfully!")
    print(f"Model saved as 'phytointel_model.pkl'")
    print(f"Number of features used: {len(feature_cols)}")
    
    # Quick accuracy check
    train_score = model.score(X_train, y_train)
    test_score = model.score(X_test, y_test)
    print(f"Training Score: {train_score:.4f}")
    print(f"Test Score: {test_score:.4f}")
    
    return model

if __name__ == "__main__":
    train_model()