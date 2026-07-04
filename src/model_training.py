import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score

# Define paths
MODEL_DIR = "/home/lurvik/healthy-lifestyle-predictor/models"
PROCESSED_DATA_PATH = "/home/lurvik/healthy-lifestyle-predictor/data/processed/train_processed.csv"

def train_and_select_best_model():
    """ 
    Trains multiple algorithms, compares their F1-scores, 
    and saves the best performing model.
    """
    
    # 1. Load the processed dataset
    print("Loading processed data...")
    try:
        df = pd.read_csv(PROCESSED_DATA_PATH)
    except FileNotFoundError:
        print(f"Error: Could not find {PROCESSED_DATA_PATH}.")
        return
    
    # 2. Separate Features (X) and Target (y)
    y = df['Healthy']
    X = df.drop(columns=['Healthy'])
    
    # 3. Train-Test Split (80% training, 20% validation)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # 4. Define the models to train
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42),
        "Decision Tree": DecisionTreeClassifier(class_weight='balanced', random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42),
        "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
    }
    
    # Dictionary to store the evaluation results
    results = {}
    best_model_name = ""
    best_model_score = 0
    best_model_obj = None

    # 5. Train and evaluate each model
    print("\n--- Training and Evaluating Models ---")
    for name, model in models.items():
        # Train
        model.fit(X_train, y_train)
        
        # Predict
        y_pred = model.predict(X_test)
        
        # Evaluate using Macro F1-Score (better for imbalanced classes)
        macro_f1 = f1_score(y_test, y_pred, average='macro')
        accuracy = accuracy_score(y_test, y_pred)
        
        results[name] = {'Accuracy': accuracy, 'Macro_F1': macro_f1}
        print(f"{name} -> Accuracy: {accuracy:.4f} | Macro F1-Score: {macro_f1:.4f}")
        
        # Check if this is the best model so far
        if macro_f1 > best_model_score:
            best_model_score = macro_f1
            best_model_name = name
            best_model_obj = model

    # 6. Announce the winner
    print("\n==================================================")
    print(f"🏆 BEST MODEL: {best_model_name} with an F1-Score of {best_model_score:.4f}")
    print("==================================================")
    
    # Print the full classification report for the winning model
    print("\nWinning Model Classification Report:")
    best_predictions = best_model_obj.predict(X_test)
    print(classification_report(y_test, best_predictions))
    
    # 7. Save ONLY the best model for deployment
    os.makedirs(MODEL_DIR, exist_ok=True)
    model_path = os.path.join(MODEL_DIR, 'best_model.pkl')
    joblib.dump(best_model_obj, model_path)
    print(f"\nSuccess! The best model ({best_model_name}) was saved to: {model_path}")

if __name__ == "__main__":
    train_and_select_best_model()