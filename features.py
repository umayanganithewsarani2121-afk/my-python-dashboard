import pandas as pd
import numpy as np

def engineer_features(file_path='processed_data.csv'):
    df = pd.read_csv(file_path, parse_dates=['date'])
    df = df.sort_values('date')
    
    print(f"Starting Feature Engineering on {df.shape} data...")
    
    # Temporal Features
    df['day_of_year'] = df['date'].dt.dayofyear
    df['month'] = df['date'].dt.month
    
    # Rolling Statistics (7-day and 30-day)
    for window in [7, 30]:
        df[f'Tmax_rolling_mean_{window}'] = df.groupby('latitude')['Tmax'].transform(
            lambda x: x.rolling(window, min_periods=1).mean()
        )
        df[f'Psum_rolling_mean_{window}'] = df.groupby('latitude')['Psum'].transform(
            lambda x: x.rolling(window, min_periods=1).mean()
        )
    
    # Thermal Stress Envelope (Paper එකේ තියෙන විදිහට)
    df['Thermal_Stress'] = df['Tmax'] - df['Tmin']
    
    # Compound Stress Index
    df['High_Temp_Low_Rain'] = df['Tmax'] * (1 - df['Psum'])
    
    # Drought Indicator
    df['Drought_Days'] = (df['Psum'] < 1).astype(int).groupby(df['latitude']).cumsum()
    
    # Lag Features
    df['Tmax_lag1'] = df.groupby('latitude')['Tmax'].shift(1)
    
    # Fill any remaining NaN
    df = df.fillna(0)
    
    df.to_csv('featured_data.csv', index=False)
    print("✅ Feature Engineering Completed Successfully!")
    print(f"New shape with engineered features: {df.shape}")
    print("Saved as 'featured_data.csv'")
    
    return df

if __name__ == "__main__":
    engineer_features()