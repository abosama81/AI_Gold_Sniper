import pandas as pd
import numpy as np
import talib
import os

def add_technical_indicators(df):
    """
    Tambahkan indikator teknikal ke dataframe
    """
    # Deteksi kolom volume yang tersedia
    volume_cols = ['tick_volume', 'volume', 'real_volume']
    available_volume = [col for col in volume_cols if col in df.columns]
    
    if not available_volume:
        print("⚠️  Tidak ada kolom volume, menggunakan dummy volume")
        df['volume'] = 1
        volume_col = 'volume'
    else:
        volume_col = available_volume[0]
        print(f"📊 Menggunakan kolom volume: {volume_col}")
    
    # Pastikan kolom yang diperlukan ada
    required_cols = ['open', 'high', 'low', 'close']
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Kolom {col} tidak ditemukan")
    
    # Moving Averages
    df['ema_5'] = talib.EMA(df['close'], timeperiod=5)
    df['ema_10'] = talib.EMA(df['close'], timeperiod=10)
    df['ema_20'] = talib.EMA(df['close'], timeperiod=20)
    df['ema_50'] = talib.EMA(df['close'], timeperiod=50)
    df['sma_20'] = talib.SMA(df['close'], timeperiod=20)
    df['sma_50'] = talib.SMA(df['close'], timeperiod=50)
    
    # MACD
    df['macd'], df['macd_signal'], df['macd_hist'] = talib.MACD(
        df['close'], fastperiod=12, slowperiod=26, signalperiod=9
    )
    
    # RSI
    df['rsi_14'] = talib.RSI(df['close'], timeperiod=14)
    
    # Bollinger Bands
    df['bb_upper'], df['bb_middle'], df['bb_lower'] = talib.BBANDS(
        df['close'], timeperiod=20, nbdevup=2, nbdevdn=2
    )
    
    # ATR (Average True Range) untuk volatility
    df['atr_14'] = talib.ATR(df['high'], df['low'], df['close'], timeperiod=14)
    
    # Stochastic
    df['stoch_k'], df['stoch_d'] = talib.STOCH(
        df['high'], df['low'], df['close'],
        fastk_period=14, slowk_period=3, slowd_period=3
    )
    
    # ADX (Average Directional Index)
    df['adx_14'] = talib.ADX(df['high'], df['low'], df['close'], timeperiod=14)
    
    # CCI (Commodity Channel Index)
    df['cci_14'] = talib.CCI(df['high'], df['low'], df['close'], timeperiod=14)
    
    # Williams %R
    df['willr_14'] = talib.WILLR(df['high'], df['low'], df['close'], timeperiod=14)
    
    # MFI (Money Flow Index) - menggunakan kolom volume yang terdeteksi
    df['mfi_14'] = talib.MFI(df['high'], df['low'], df['close'], df[volume_col], timeperiod=14)
    
    # OBV (On Balance Volume)
    df['obv'] = talib.OBV(df['close'], df[volume_col])
    
    return df

def add_price_patterns(df):
    """
    Tambahkan pola harga (price action)
    """
    # Doji
    df['doji'] = talib.CDLDOJI(df['open'], df['high'], df['low'], df['close'])
    
    # Hammer
    df['hammer'] = talib.CDLHAMMER(df['open'], df['high'], df['low'], df['close'])
    
    # Engulfing
    df['engulfing'] = talib.CDLENGULFING(df['open'], df['high'], df['low'], df['close'])
    
    # Morning/Evening Star
    df['morning_star'] = talib.CDLMORNINGSTAR(df['open'], df['high'], df['low'], df['close'])
    df['evening_star'] = talib.CDLEVENINGSTAR(df['open'], df['high'], df['low'], df['close'])
    
    # Harami
    df['harami'] = talib.CDLHARAMI(df['open'], df['high'], df['low'], df['close'])
    
    # Piercing Line
    df['piercing'] = talib.CDLPIERCING(df['open'], df['high'], df['low'], df['close'])
    
    # Dark Cloud Cover
    df['dark_cloud'] = talib.CDLDARKCLOUDCOVER(df['open'], df['high'], df['low'], df['close'])
    
    return df

def add_statistical_features(df):
    """
    Tambahkan fitur statistik
    """
    # Returns
    df['return_1'] = df['close'].pct_change(1)
    df['return_5'] = df['close'].pct_change(5)
    df['return_10'] = df['close'].pct_change(10)
    df['return_20'] = df['close'].pct_change(20)
    
    # Log returns
    df['log_return_1'] = np.log(df['close'] / df['close'].shift(1))
    
    # Volatility
    df['volatility_5'] = df['return_1'].rolling(5).std()
    df['volatility_10'] = df['return_1'].rolling(10).std()
    df['volatility_20'] = df['return_1'].rolling(20).std()
    
    # Deteksi kolom volume
    volume_cols = ['tick_volume', 'volume', 'real_volume']
    volume_col = next((col for col in volume_cols if col in df.columns), None)
    
    if volume_col:
        # Volume features
        df['volume_sma'] = df[volume_col].rolling(20).mean()
        df['volume_ratio'] = df[volume_col] / df['volume_sma']
        df['volume_spike'] = (df[volume_col] > df['volume_sma'] * 1.5).astype(int)
    
    # Price position within recent range
    df['high_10'] = df['high'].rolling(10).max()
    df['low_10'] = df['low'].rolling(10).min()
    df['price_position'] = (df['close'] - df['low_10']) / (df['high_10'] - df['low_10'])
    
    # Price distance from moving averages
    df['close_to_ema20'] = (df['close'] - df['ema_20']) / df['ema_20']
    df['close_to_sma20'] = (df['close'] - df['sma_20']) / df['sma_20']
    
    return df

def create_features_for_ml(df):
    """
    Fungsi utama untuk membuat semua fitur
    """
    print("Membuat fitur untuk machine learning...")
    
    # Copy dataframe
    df_features = df.copy()
    
    # Tambahkan semua fitur
    print("📈 Menambahkan indikator teknikal...")
    df_features = add_technical_indicators(df_features)
    
    print("🕯️ Menambahkan pola harga...")
    df_features = add_price_patterns(df_features)
    
    print("📊 Menambahkan fitur statistik...")
    df_features = add_statistical_features(df_features)
    
    # Buat target (untuk training) - prediksi arah 12 candle ke depan (1 jam untuk M5)
    print("🎯 Membuat target prediksi...")
    df_features['target'] = (df_features['close'].shift(-12) > df_features['close']).astype(int)
    
    # Hapus baris dengan NaN
    before = len(df_features)
    df_features = df_features.dropna()
    after = len(df_features)
    
    print(f"📉 Menghapus {before - after} baris dengan NaN")
    
    return df_features

# Test
if __name__ == "__main__":
    # Tentukan path
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(script_dir)
    
    input_file = os.path.join(project_dir, '01_data', 'raw', 'gold_data_complete.csv')
    output_file = os.path.join(project_dir, '01_data', 'processed', 'gold_features.csv')
    
    print(f"📂 Loading data from: {input_file}")
    
    # Load data
    df = pd.read_csv(input_file)
    print(f"📊 Shape asli: {df.shape}")
    print(f"📋 Kolom: {list(df.columns)}")
    
    # Create features
    df_with_features = create_features_for_ml(df)
    
    print(f"\n📊 Shape dengan fitur: {df_with_features.shape}")
    print(f"📋 Total fitur: {len(df_with_features.columns)}")
    print(f"📋 5 fitur pertama: {list(df_with_features.columns)[:10]}")
    
    # Buat folder processed jika belum ada
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    # Save
    df_with_features.to_csv(output_file, index=False)
    print(f"\n✅ Data dengan fitur tersimpan di: {output_file}")