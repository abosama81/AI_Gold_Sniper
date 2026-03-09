import MetaTrader5 as mt5
import pandas as pd
import datetime
import os

# Inisialisasi MT5
if not mt5.initialize():
    print("Gagal inisialisasi MT5")
    quit()

print("MT5 berhasil diinisialisasi")

def fetch_gold_data_historical(from_date, to_date, timeframe=mt5.TIMEFRAME_M5):
    """
    Ambil data XAUUSD historis dari rentang tanggal tertentu
    """
    symbol = "XAUUSD"
    
    # Pastikan simbol tersedia
    if not mt5.symbol_select(symbol, True):
        print(f"Gagal select {symbol}")
        return None
    
    # Konversi ke datetime MT5
    from_date = datetime.datetime(from_date[0], from_date[1], from_date[2])
    to_date = datetime.datetime(to_date[0], to_date[1], to_date[2])
    
    # Ambil data
    rates = mt5.copy_rates_range(symbol, timeframe, from_date, to_date)
    
    if rates is None or len(rates) == 0:
        print(f"Tidak ada data untuk periode {from_date} - {to_date}")
        return None
    
    # Convert ke DataFrame
    df = pd.DataFrame(rates)
    df['time'] = pd.to_datetime(df['time'], unit='s')
    
    return df

def fetch_gold_data_recent(bars=10000):
    """
    Ambil data XAUUSD terkini (default untuk realtime)
    """
    symbol = "XAUUSD"
    
    if not mt5.symbol_select(symbol, True):
        print(f"Gagal select {symbol}")
        return None
    
    rates = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M5, 0, bars)
    
    if rates is None:
        print(f"Gagal ambil data: {mt5.last_error()}")
        return None
    
    df = pd.DataFrame(rates)
    df['time'] = pd.to_datetime(df['time'], unit='s')
    
    return df

# Test fungsi
if __name__ == "__main__":
    # === AMBIL DATA 2025 (JANUARI - DESEMBER) ===
    print("\n📅 Mengambil data 2025...")
    df_2025 = fetch_gold_data_historical(
        from_date=(2025, 1, 1),
        to_date=(2025, 12, 31)
    )
    
    if df_2025 is not None:
        print(df_2025.head())
        print(f"Total data 2025: {len(df_2025)} bar")
        
        # Simpan data 2025
        script_dir = os.path.dirname(os.path.abspath(__file__))
        project_dir = os.path.dirname(script_dir)
        raw_dir = os.path.join(project_dir, '01_data', 'raw')
        os.makedirs(raw_dir, exist_ok=True)
        
        output_file = os.path.join(raw_dir, 'gold_data_2025.csv')
        df_2025.to_csv(output_file, index=False)
        print(f"✅ Data 2025 tersimpan di: {output_file}")
    
    # === AMBIL DATA 2026 (UNTUK REALTIME) ===
    print("\n📅 Mengambil data 2026...")
    df_2026 = fetch_gold_data_recent(bars=10000)
    
    if df_2026 is not None:
        print(df_2026.head())
        print(f"Total data 2026: {len(df_2026)} bar")
        
        script_dir = os.path.dirname(os.path.abspath(__file__))
        project_dir = os.path.dirname(script_dir)
        raw_dir = os.path.join(project_dir, '01_data', 'raw')
        
        output_file = os.path.join(raw_dir, 'gold_data_2026.csv')
        df_2026.to_csv(output_file, index=False)
        print(f"✅ Data 2026 tersimpan di: {output_file}")
    
    # === GABUNGKAN SEMUA DATA ===
    print("\n📊 Menggabungkan data 2025 dan 2026...")
    
    if os.path.exists(os.path.join(raw_dir, 'gold_data_2025.csv')):
        df_2025 = pd.read_csv(os.path.join(raw_dir, 'gold_data_2025.csv'))
        df_2025['time'] = pd.to_datetime(df_2025['time'])
        
    if os.path.exists(os.path.join(raw_dir, 'gold_data_2026.csv')):
        df_2026 = pd.read_csv(os.path.join(raw_dir, 'gold_data_2026.csv'))
        df_2026['time'] = pd.to_datetime(df_2026['time'])
    
    # Gabungkan
    df_all = pd.concat([df_2025, df_2026], ignore_index=True)
    df_all = df_all.sort_values('time').drop_duplicates(subset=['time'])
    
    print(f"Total data gabungan: {len(df_all)} bar")
    print(f"Periode: {df_all['time'].min()} hingga {df_all['time'].max()}")
    
    # Simpan data gabungan
    output_file = os.path.join(raw_dir, 'gold_data_complete.csv')
    df_all.to_csv(output_file, index=False)
    print(f"✅ Data lengkap tersimpan di: {output_file}")