import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
import joblib
import matplotlib.pyplot as plt

def prepare_data(df, feature_cols, target_col='target'):
    """
    Siapkan data untuk training
    """
    # Hapus kolom yang tidak diperlukan
    exclude_cols = ['time', 'target', 'real_volume', 'spread']
    feature_cols = [col for col in feature_cols if col not in exclude_cols]
    
    X = df[feature_cols].values
    y = df[target_col].values
    
    # Handle missing values
    X = np.nan_to_num(X, nan=0.0)
    
    return X, y, feature_cols

def train_xgboost_model():
    """
    Latih model XGBoost
    """
    print("Loading data...")
    df = pd.read_csv('01_data/processed/gold_features.csv')
    
    # Pilih fitur untuk training
    feature_cols = [col for col in df.columns if col not in ['time', 'target', 'real_volume', 'spread']]
    
    print(f"Total features: {len(feature_cols)}")
    print(f"Sample features: {feature_cols[:10]}")
    
    # Prepare data
    X, y, used_features = prepare_data(df, feature_cols)
    
    print(f"X shape: {X.shape}")
    print(f"y distribution: {np.bincount(y)}")
    
    # Time series cross validation
    tscv = TimeSeriesSplit(n_splits=5)
    
    # Initialize model
    model = XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        use_label_encoder=False,
        eval_metric='logloss'
    )
    
    # Cross validation
    scores = []
    for train_idx, val_idx in tscv.split(X):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)
        score = accuracy_score(y_val, y_pred)
        scores.append(score)
        print(f"Fold accuracy: {score:.4f}")
    
    print(f"\nAverage CV Accuracy: {np.mean(scores):.4f} (+/- {np.std(scores)*2:.4f})")
    
    # Train final model on all data
    print("\nTraining final model on all data...")
    model.fit(X, y)
    
    # Feature importance
    importance = model.feature_importances_
    indices = np.argsort(importance)[::-1]
    
    print("\nTop 10 Most Important Features:")
    for i in range(10):
        print(f"{i+1}. {used_features[indices[i]]}: {importance[indices[i]]:.4f}")
    
    # Plot feature importance
    plt.figure(figsize=(12, 6))
    plt.title('Feature Importance')
    plt.bar(range(10), importance[indices[:10]])
    plt.xticks(range(10), [used_features[i] for i in indices[:10]], rotation=45)
    plt.tight_layout()
    plt.savefig('05_tests/feature_importance.png')
    
    # Save model
    joblib.dump(model, '01_data/models/xgboost_gold_model.pkl')
    joblib.dump(used_features, '01_data/models/feature_list.pkl')
    
    print("\nModel saved to 01_data/models/xgboost_gold_model.pkl")
    
    return model, used_features

if __name__ == "__main__":
    model, features = train_xgboost_model()