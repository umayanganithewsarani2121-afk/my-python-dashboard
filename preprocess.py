import pandas as pd
from sklearn.impute import KNNImputer
from sklearn.preprocessing import MinMaxScaler

def load_and_preprocess(file_path='Sri_Lanka_Climate_Data.csv'):
    # Load the data
    df = pd.read_csv(file_path, parse_dates=['date'])
    df = df.sort_values('date')
    
    print(f"Original data shape: {df.shape}")
    
    # Rename columns to match the research paper
    df = df.rename(columns={
        'temperature_2m_max': 'Tmax',
        'temperature_2m_min': 'Tmin',
        'precipitation_sum': 'Psum'
    })
    
    numeric_cols = ['Tmax', 'Tmin', 'Psum']
    
    # Handle missing values
    imputer = KNNImputer(n_neighbors=5)
    df[numeric_cols] = imputer.fit_transform(df[numeric_cols])
    
    # Scale the features
    scaler = MinMaxScaler()
    df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
    
    # Save processed data
    df.to_csv('processed_data.csv', index=False)
    
    print("✅ Preprocessing Completed Successfully!")
    print("Processed data saved as 'processed_data.csv'")
    print(f"New shape: {df.shape}")
    
    return df

if __name__ == "__main__":
    load_and_preprocess()