"""
BACKTEST 2025 - MENGGUNAKAN SPREAD SEBENAR DARI DATA MT5
"""

import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import os

class Backtest2025RealSpread:
    def __init__(self, 
                 model_path='01_data/models/xgboost_gold_model.pkl',
                 features_path='01_data/models/feature_list.pkl',
                 data_path='01_data/processed/gold_features.csv'):
        
        print("="*80)
        print("📊 BACKTEST 2025 - MENGGUNAKAN SPREAD SEBENAR DARI DATA")
        print("="*80)
        
        # Load model
        self.model = joblib.load(model_path)
        self.feature_list = joblib.load(features_path)
        
        # Load data
        self.df = pd.read_csv(data_path)
        self.df['time'] = pd.to_datetime(self.df['time'])
        
        # Filter 2025
        self.df = self.df[(self.df['time'] >= '2025-01-01') & 
                          (self.df['time'] <= '2025-12-31')]
        self.df['month'] = self.df['time'].dt.month
        self.df['month_name'] = self.df['time'].dt.strftime('%B')
        
        # ===== PARAMETER TRADING =====
        self.initial_balance = 1000
        self.lot_size = 0.01
        self.sl_points = 50
        self.tp_points = 100
        self.confidence_threshold = 0.58
        self.max_spread = 35           # Tolak spread >35
        self.use_commission = True
        self.commission_per_lot = 5.0
        self.commission = self.commission_per_lot * self.lot_size * 2
        # ==============================
        
        self.balance = self.initial_balance
        self.monthly_results = []
        self.all_trades = []
        self.equity_curve = []
        
        # Analisis spread dalam data
        self.analyze_spread_data()
    
    def analyze_spread_data(self):
        """Analisis statistik spread dalam data"""
        print(f"\n📊 ANALISIS SPREAD DARI DATA 2025:")
        print(f"   Min Spread: {self.df['spread'].min()} points")
        print(f"   Max Spread: {self.df['spread'].max()} points")
        print(f"   Avg Spread: {self.df['spread'].mean():.1f} points")
        print(f"   Median Spread: {self.df['spread'].median()} points")
        
        # Kira quantiles
        q25 = self.df['spread'].quantile(0.25)
        q75 = self.df['spread'].quantile(0.75)
        print(f"   25% Quantile: {q25} points")
        print(f"   75% Quantile: {q75} points")
        
        # Kira peratus spread >50
        spread_high = len(self.df[self.df['spread'] > 50])
        total = len(self.df)
        print(f"   Spread >50: {spread_high} bars ({spread_high/total*100:.2f}%)")
        
        # Analisis mengikut bulan
        monthly_spread = self.df.groupby('month')['spread'].agg(['mean', 'max'])
        print(f"\n📈 SPREAD MENGIKUT BULAN:")
        for month, row in monthly_spread.iterrows():
            month_name = pd.Timestamp(2025, month, 1).strftime('%B')
            print(f"   {month_name:10}: Mean {row['mean']:.1f}, Max {row['max']}")
    
    def run_backtest(self):
        """Jalankan backtest dengan spread sebenar"""
        print(f"\n{'='*80}")
        print(f"🚀 MEMULAI BACKTEST DENGAN SPREAD SEBENAR")
        print(f"{'='*80}")
        
        position = None
        entry_price = 0
        entry_time = None
        sl = 0
        tp = 0
        current_month = 1
        
        # Tracking statistik
        spread_rejected = 0
        spread_accepted = 0
        total_spread_cost = 0
        wins = 0
        losses = 0
        
        total_bars = len(self.df)
        
        for idx, row in self.df.iterrows():
            if idx % 5000 == 0:
                print(f"   Progress: {idx}/{total_bars} bars ({(idx/total_bars*100):.1f}%)")
            
            current_time = row['time']
            current_month = row['month']
            
            # ===== GUNA SPREAD SEBENAR DARI DATA =====
            spread_points = row['spread']  # Ambil dari column spread!
            spread_value = spread_points * 0.01
            
            mid_price = row['close']
            bid_price = mid_price
            ask_price = mid_price + spread_value
            
            # Spread filter
            if spread_points > self.max_spread:
                spread_rejected += 1
                continue
            
            spread_accepted += 1
            
            # Kira equity
            current_equity = self.balance
            if position == 'buy':
                current_equity = self.balance + (bid_price - entry_price) * 100 * self.lot_size
            elif position == 'sell':
                current_equity = self.balance + (entry_price - ask_price) * 100 * self.lot_size
            
            self.equity_curve.append({
                'time': current_time,
                'equity': current_equity,
                'balance': self.balance,
                'month': current_month,
                'spread': spread_points
            })
            
            # Trading logic
            if position is None:
                # Prepare features
                features = []
                for feature in self.feature_list:
                    if feature in row.index:
                        value = row[feature]
                        if pd.isna(value):
                            value = 0
                        features.append(value)
                    else:
                        features.append(0)
                features = np.array(features).reshape(1, -1)
                
                # Predict
                pred = self.model.predict(features)[0]
                proba = self.model.predict_proba(features)[0]
                confidence = proba[1] if pred == 1 else proba[0]
                
                if confidence >= self.confidence_threshold:
                    if pred == 1:  # BUY
                        entry_price = ask_price
                        position = 'buy'
                        entry_time = current_time
                        sl = entry_price - (self.sl_points * 0.01)
                        tp = entry_price + (self.tp_points * 0.01)
                        
                    else:  # SELL
                        entry_price = bid_price
                        position = 'sell'
                        entry_time = current_time
                        sl = entry_price + (self.sl_points * 0.01)
                        tp = entry_price - (self.tp_points * 0.01)
            
            else:
                # Cek exit
                exit_signal = False
                exit_reason = ""
                exit_price = mid_price
                
                if position == 'buy':
                    if bid_price >= tp:
                        exit_signal = True
                        exit_reason = "TP"
                        exit_price = tp
                    elif bid_price <= sl:
                        exit_signal = True
                        exit_reason = "SL"
                        exit_price = sl
                else:
                    if ask_price <= tp:
                        exit_signal = True
                        exit_reason = "TP"
                        exit_price = tp
                    elif ask_price >= sl:
                        exit_signal = True
                        exit_reason = "SL"
                        exit_price = sl
                
                # Timeout
                if entry_time and (current_time - entry_time).total_seconds() > 12 * 3600:
                    exit_signal = True
                    exit_reason = "TIMEOUT"
                    exit_price = ask_price if position == 'sell' else bid_price
                
                if exit_signal:
                    if position == 'buy':
                        raw_profit = (exit_price - entry_price) * 100 * self.lot_size
                    else:
                        raw_profit = (entry_price - exit_price) * 100 * self.lot_size
                    
                    # Kira kos
                    spread_cost = spread_points * 0.01 * 100 * self.lot_size
                    commission_cost = self.commission
                    total_costs = spread_cost + commission_cost
                    net_profit = raw_profit - total_costs
                    
                    self.balance += net_profit
                    total_spread_cost += spread_cost
                    
                    if net_profit > 0:
                        wins += 1
                    else:
                        losses += 1
                    
                    self.all_trades.append({
                        'date': entry_time,
                        'exit_date': current_time,
                        'type': position.upper(),
                        'entry': entry_price,
                        'exit': exit_price,
                        'raw_profit': raw_profit,
                        'spread_cost': spread_cost,
                        'commission': commission_cost,
                        'net_profit': net_profit,
                        'balance': self.balance,
                        'month': current_month,
                        'spread_points': spread_points
                    })
                    
                    position = None
        
        # Print results
        self.print_summary(spread_rejected, spread_accepted, total_spread_cost, wins, losses)
        self.plot_results()
    
    def print_summary(self, spread_rejected, spread_accepted, total_spread_cost, wins, losses):
        """Print summary"""
        print("\n" + "="*80)
        print("📊 FINAL SUMMARY - BACKTEST DENGAN SPREAD SEBENAR")
        print("="*80)
        
        total_trades = len(self.all_trades)
        final_balance = self.balance
        total_return = (final_balance / self.initial_balance - 1) * 100
        win_rate = (wins / total_trades * 100) if total_trades > 0 else 0
        
        print(f"\n📈 OVERALL STATISTICS:")
        print(f"   Modal Awal: ${self.initial_balance:,.2f}")
        print(f"   Modal Akhir: ${final_balance:,.2f}")
        print(f"   Total Return: {total_return:.1f}%")
        print(f"   Total Trades: {total_trades}")
        print(f"   Win/Loss: {wins}/{losses}")
        print(f"   Win Rate: {win_rate:.1f}%")
        
        print(f"\n📊 SPREAD STATISTICS SEBENAR:")
        print(f"   Spread Rejected (>{self.max_spread}): {spread_rejected:,}")
        print(f"   Spread Accepted (<{self.max_spread}): {spread_accepted:,}")
        print(f"   Total Spread Cost: ${total_spread_cost:,.2f}")
        print(f"   Average Spread: ${total_spread_cost/total_trades:.2f} per trade" if total_trades > 0 else "")

if __name__ == "__main__":
    backtest = Backtest2025RealSpread()
    backtest.run_backtest()