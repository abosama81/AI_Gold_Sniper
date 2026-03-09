"""
FETCH DATA XAUUSD 2025
Mengambil data historis Gold dari Januari - Desember 2025
"""

import MetaTrader5 as mt5
import pandas as pd
import datetime
import os
import time

# Inisialisasi MT5
if not mt5.initialize():
    print("❌ Gagal inisialisasi MT5")
    quit()

print("✅ MT5 berhasil diinisialisasi")

def fetch_month_data(year, month, timeframe=mt5.TIMEFRAME_M5):
    """
    Ambil data untuk satu bulan tertentu
    """
    symbol = "XAUUSD"
    
    # Pastikan simbol tersedia
    if not mt5.symbol_select(symbol, True):
        print(f"❌ Gagal select {symbol}")
        return None
    
    # Tentukan tanggal awal dan akhir bulan
    start_date = datetime.datetime(year, month, 1)
    
    if month == 12:
        end_date = datetime.datetime(year + 1, 1, 1)
    else:
        end_date = datetime.datetime(year, month + 1, 1)
    
    print(f"📅 Mengambil data: {start_date.strftime('%B %Y')}...")
    
    # Ambil data
    rates = mt5.copy_rates_range(symbol, timeframe, start_date, end_date)
    
    if rates is None or len(rates) == 0:
        print(f"⚠️  Tidak ada data untuk {start_date.strftime('%B %Y')}")
        return None
    
    # Convert ke DataFrame
    df = pd.DataFrame(rates)
    df['time'] = pd.to_datetime(df['time'], unit='s')
    
    print(f"   ✅ {len(df)} bars")
    
    return df

def main():
    print("="*60)
    print("📊 FETCH XAUUSD DATA 2025")
    print("="*60)
    
    # Buat folder untuk menyimpan data
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(script_dir)
    raw_dir = os.path.join(project_dir, '01_data', 'raw')
    os.makedirs(raw_dir, exist_ok=True)
    
    all_data = []
    
    # Ambil data per bulan (Jan - Des 2025)
    for month in range(1, 13):
        df_month = fetch_month_data(2025, month)
        
        if df_month is not None and len(df_month) > 0:
            all_data.append(df_month)
            
            # Simpan per bulan (optional)
            month_file = os.path.join(raw_dir, f'gold_2025_{month:02d}.csv')
            df_month.to_csv(month_file, index=False)
        
        # Delay agar tidak membebani server
        time.sleep(1)
    
    if all_data:
        # Gabungkan semua data
        df_all = pd.concat(all_data, ignore_index=True)
        df_all = df_all.sort_values('time').drop_duplicates(subset=['time'])
        
        print("\n" + "="*60)
        print("📊 RINGKASAN DATA 2025")
        print("="*60)
        print(f"Total data: {len(df_all):,} bars (M5)")
        print(f"Periode: {df_all['time'].min()} hingga {df_all['time'].max()}")
        print(f"Bulan: {df_all['time'].dt.month.nunique()}/12")
        
        # Simpan data lengkap
        output_file = os.path.join(raw_dir, 'gold_data_2025.csv')
        df_all.to_csv(output_file, index=False)
        print(f"\n✅ Data 2025 tersimpan di: {output_file}")
        
        # Buat juga data gabungan dengan 2026
        if os.path.exists(os.path.join(raw_dir, 'gold_data_2026.csv')):
            df_2026 = pd.read_csv(os.path.join(raw_dir, 'gold_data_2026.csv'))
            df_2026['time'] = pd.to_datetime(df_2026['time'])
            
            df_complete = pd.concat([df_all, df_2026], ignore_index=True)
            df_complete = df_complete.sort_values('time').drop_duplicates(subset=['time'])
            
            complete_file = os.path.join(raw_dir, 'gold_data_complete.csv')
            df_complete.to_csv(complete_file, index=False)
            print(f"✅ Data lengkap (2025-2026) tersimpan di: {complete_file}")
    else:
        print("\n❌ TIDAK ADA DATA 2025 YANG DIPEROLEH")
        print("Kemungkinan penyebab:")
        print("1. Broker Anda tidak menyediakan data historis 2025")
        print("2. Koneksi ke server bermasalah")
        print("3. Perlu setting MT5 untuk download data historis")

if __name__ == "__main__":
    main()