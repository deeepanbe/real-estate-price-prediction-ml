#!/usr/bin/env python3
"""
Real Estate Price Prediction Model
Author: Deepanraj A - Data Analyst
GitHub: deeepanbe

Predicts property prices using Gradient Boosting Regressor with advanced feature engineering.
Includes property age calculation, price per sqft, and renovation indicators.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler
import joblib
import warnings
warnings.filterwarnings('ignore')

def load_data(file_path='property_data.csv'):
    """
    Load real estate property data
    Expected columns: sqft, bedrooms, bathrooms, year_built, location_score, price
    """
    try:
        df = pd.read_csv(file_path)
        print(f"Data loaded successfully: {df.shape[0]} properties")
        return df
    except FileNotFoundError:
        print(f"File {file_path} not found. Generating sample data...")
        np.random.seed(42)
        n_samples = 1000
        data = {
            'sqft': np.random.randint(800, 5000, n_samples),
            'bedrooms': np.random.randint(1, 6, n_samples),
            'bathrooms': np.random.randint(1, 4, n_samples),
            'year_built': np.random.randint(1950, 2023, n_samples),
            'location_score': np.random.uniform(3, 10, n_samples),
            'renovated': np.random.choice([0, 1], n_samples),
        }
        df = pd.DataFrame(data)
        df['price'] = (df['sqft'] * 250 + df['bedrooms'] * 30000 + 
                      df['bathrooms'] * 15000 + (2023 - df['year_built']) * -2000 +
                      df['location_score'] * 20000 + df['renovated'] * 50000 +
                      np.random.normal(0, 30000, n_samples))
        return df

def engineer_features(df):
    """
    Create advanced real estate features
    """
    df = df.copy()
    
    # Property age
    current_year = 2024
    df['property_age'] = current_year - df['year_built']
    
    # Price per square foot indicator (will be calculated during prediction)
    df['total_rooms'] = df['bedrooms'] + df['bathrooms']
    
    # Age categories
    df['is_new_construction'] = (df['property_age'] <= 5).astype(int)
    df['is_old_property'] = (df['property_age'] > 40).astype(int)
    
    # Room density
    df['room_per_sqft'] = df['total_rooms'] / df['sqft']
    
    # Location quality indicator
    df['premium_location'] = (df['location_score'] >= 8).astype(int)
    
    print(f"Feature engineering completed: {df.shape[1]} features")
    return df

def train_model(X_train, y_train):
    """
    Train Gradient Boosting model for price prediction
    """
    print("\nTraining Gradient Boosting Regressor...")
    
    model = GradientBoostingRegressor(
        n_estimators=200,
        learning_rate=0.1,
        max_depth=5,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        verbose=0
    )
    
    model.fit(X_train, y_train)
    print("Model training completed!")
    return model

def evaluate_model(model, X_test, y_test):
    """
    Evaluate model performance on test set
    """
    predictions = model.predict(X_test)
    
    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)
    
    print("\n=== Model Performance ===")
    print(f"RMSE: ${rmse:,.2f}")
    print(f"MAE: ${mae:,.2f}")
    print(f"R² Score: {r2:.4f}")
    
    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': X_test.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\n=== Top 5 Important Features ===")
    print(feature_importance.head())
    
    return predictions, r2

def main():
    """
    Main execution pipeline for real estate price prediction
    """
    print("Real Estate Price Prediction Model")
    print("=" * 50)
    
    # Load data
    df = load_data()
    
    # Feature engineering
    df = engineer_features(df)
    
    # Prepare features and target
    feature_cols = ['sqft', 'bedrooms', 'bathrooms', 'property_age', 
                   'location_score', 'total_rooms', 'room_per_sqft',
                   'is_new_construction', 'is_old_property', 'premium_location']
    
    if 'renovated' in df.columns:
        feature_cols.append('renovated')
    
    X = df[feature_cols]
    y = df['price']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    X_train = pd.DataFrame(X_train_scaled, columns=X_train.columns)
    X_test = pd.DataFrame(X_test_scaled, columns=X_test.columns)
    
    # Train model
    model = train_model(X_train, y_train)
    
    # Evaluate
    predictions, r2 = evaluate_model(model, X_test, y_test)
    
    # Save model and scaler
    joblib.dump(model, 'property_price_model.pkl')
    joblib.dump(scaler, 'price_scaler.pkl')
    print("\nModel and scaler saved successfully!")
    
    # Sample predictions
    print("\n=== Sample Predictions ===")
    sample_df = pd.DataFrame({
        'Actual Price': y_test.head(),
        'Predicted Price': predictions[:5]
    })
    sample_df['Difference'] = sample_df['Actual Price'] - sample_df['Predicted Price']
    print(sample_df)
    
    print(f"\nModel achieved {r2:.1%} accuracy for property valuation!")

if __name__ == "__main__":
    main()
