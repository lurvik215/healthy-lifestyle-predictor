import pandas as pd
import numpy as np
import joblib
import os
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# Define paths for saving models/encoders
MODEL_DIR = "/home/lurvik/healthy-lifestyle-predictor/models"
os.makedirs(MODEL_DIR, exist_ok=True)

def clean_data(df):
    """ Executes all data cleaning steps. """
    df_clean = df.copy()

    # 1. Drop Irrelevant and Zero-Variance Features
    # 'Any heriditary condition?' is always 'Stable', so it's useless for ML
    cols_to_drop = ['ID1', 'ID2', 'Any heriditary condition?']
    df_clean = df_clean.drop(columns=cols_to_drop, errors='ignore')

    # 2. Handle Missing Data
    lifestyle_cols = [
        'Follow Diet', 'Physical activity', 'Regular sleeping hours', 
        'Alcohol consumption', 'Social interaction', 'Taking supplements', 
        'Mental health management', 'Illness count last year'
    ]
    
    for col in lifestyle_cols:
        if col in df_clean.columns:
            mode_val = df_clean[col].mode()[0]
            df_clean[col] = df_clean[col].fillna(mode_val)
            
    if 'Food preference' in df_clean.columns:
        df_clean['Food preference'] = df_clean['Food preference'].fillna('Unknown')

    # 3. Handle Duplicates
    df_clean = df_clean.drop_duplicates()

    # 4. Treat Extreme Outliers (Clipping)
    if 'Age' in df_clean.columns:
        df_clean['Age'] = df_clean['Age'].clip(lower=0, upper=100)
    if 'BMI' in df_clean.columns:
        df_clean['BMI'] = df_clean['BMI'].clip(lower=10, upper=50)

    return df_clean

def preprocess_features(df, is_training=True):
    """
    Encodes categoricals and scales numericals.
    If is_training=True: Fits the Scaler/Encoder and saves them as .pkl
    If is_training=False: Loads the saved Scaler/Encoder to transform new web app data
    """
    df_processed = df.copy()
    
    # Define column types
    categorical_cols = ['Smoker?', 'Living in?', 'Food preference']
    numerical_cols = ['Age', 'BMI', 'Illness count last year', 'Specific ailments']
    
    # ---------------------------------------------------------
    # 1. Categorical Encoding (One-Hot)
    # ---------------------------------------------------------
    encoder_path = os.path.join(MODEL_DIR, 'ohe_encoder.pkl')
    
    if is_training:
        encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
        encoded_arrays = encoder.fit_transform(df_processed[categorical_cols])
        # Save encoder for web app deployment
        joblib.dump(encoder, encoder_path)
    else:
        # Load encoder during deployment
        encoder = joblib.load(encoder_path)
        encoded_arrays = encoder.transform(df_processed[categorical_cols])
        
    # Convert encoded arrays back to a dataframe and merge
    encoded_df = pd.DataFrame(encoded_arrays, columns=encoder.get_feature_names_out(categorical_cols), index=df_processed.index)
    df_processed = pd.concat([df_processed.drop(columns=categorical_cols), encoded_df], axis=1)

    # ---------------------------------------------------------
    # 2. Numerical Scaling (StandardScaler)
    # ---------------------------------------------------------
    scaler_path = os.path.join(MODEL_DIR, 'scaler.pkl')
    
    if is_training:
        scaler = StandardScaler()
        df_processed[numerical_cols] = scaler.fit_transform(df_processed[numerical_cols])
        # Save scaler for web app deployment
        joblib.dump(scaler, scaler_path)
    else:
        # Load scaler during deployment
        scaler = joblib.load(scaler_path)
        df_processed[numerical_cols] = scaler.transform(df_processed[numerical_cols])
        
    return df_processed

if __name__ == "__main__":
    # Test the script locally
    try:
        train_path = "/home/lurvik/healthy-lifestyle-predictor/data/raw/Train_Data.csv" 
        raw_data = pd.read_csv(train_path)
        
        print("Cleaning data...")
        cleaned_data = clean_data(raw_data)
        
        print("Preprocessing features (Encoding & Scaling)...")
        # Target variable doesn't get scaled/encoded, so we separate it temporarily
        if 'Healthy' in cleaned_data.columns:
            y = cleaned_data['Healthy']
            X = cleaned_data.drop(columns=['Healthy'])
            
            X_processed = preprocess_features(X, is_training=True)
            
            # Reattach target and save to processed folder
            final_df = pd.concat([X_processed, y], axis=1)
            
            # Save the fully processed dataset for the model training script
            processed_path = "/home/lurvik/healthy-lifestyle-predictor/data/processed/train_processed.csv"
            final_df.to_csv(processed_path, index=False)
            print(f"\nSuccess! Processed data saved to: {processed_path}")
            print(f"Deployment artifacts (scaler.pkl, ohe_encoder.pkl) saved to: {MODEL_DIR}")
            print(f"Final feature count: {final_df.shape[1] - 1}") # -1 for target
            
    except FileNotFoundError as e:
        print(f"File Error: {e}")