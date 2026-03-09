import numpy as np
import pandas as pd
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.preprocessing import MinMaxScaler
import joblib

def create_sequences(data, seq_length=60):
    """
    Buat sequences untuk LSTM
    """
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:i+seq_length])
        y.append(data[i+seq_length, 0])  # Predict next close
    return np.array(X), np.array(y)

def train_lstm_model():
    """
    Latih model LSTM
    """
    print("Loading data...")
    df = pd.read_csv('01_data/processed/gold_features.csv')
    
    # Pilih fitur untuk LSTM
    feature_cols = ['open', 'high', 'low', 'close', 'rsi_14', 'macd', 'atr_14']
    data = df[feature_cols].values
    
    # Normalisasi data
    scaler = MinMaxScaler()
    data_scaled = scaler.fit_transform(data)
    
    # Buat sequences
    seq_length = 60  # 60 candle M5 = 5 jam
    X, y = create_sequences(data_scaled, seq_length)
    
    print(f"X shape: {X.shape}")
    print(f"y shape: {y.shape}")
    
    # Split data
    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    
    # Build LSTM model
    model = Sequential([
        LSTM(50, return_sequences=True, input_shape=(X.shape[1], X.shape[2])),
        Dropout(0.2),
        LSTM(50, return_sequences=False),
        Dropout(0.2),
        Dense(25),
        Dense(1)
    ])
    
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    print(model.summary())
    
    # Callbacks
    early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
    checkpoint = ModelCheckpoint('01_data/models/lstm_best.h5', monitor='val_loss', save_best_only=True)
    
    # Train
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=50,
        batch_size=32,
        callbacks=[early_stop, checkpoint],
        verbose=1
    )
    
    # Save model and scaler
    model.save('01_data/models/lstm_gold_model.h5')
    joblib.dump(scaler, '01_data/models/lstm_scaler.pkl')
    
    print("LSTM model saved")
    
    return model, scaler

if __name__ == "__main__":
    train_lstm_model()