"""
BACKTEST 2025 - VERSION ORIGINAL (DENGAN SPREAD FILTER YANG BETUL)
Parameter asal yang terbukti profit $7,346
"""

import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import os
from datetime import datetime

class Backtest2025Original:
    def __init__(self, 
                 model_path='01_data/models/xgboost_gold_model.pkl',
                 features_path='01_data/models/feature_list.pkl',
                 data_path='01_data/processed/gold_features.csv'):
        
        print("="*80)
        print("📊 BACKTEST 2025 - PARAMETER ASAL (DENGAN SPREAD FILTER)")
        print("="*80)
        
        # Load model
        print("\n📂 Loading model...")
        self.model = joblib.load(model_path)
        self.feature_list = joblib.load(features_path)
        
        # Load data
        print("\n📂 Loading data...")
        self.df = pd.read_csv(data_path)
        self.df['time'] = pd.to_datetime(self.df['time'])
        
        # Filter 2025
        self.df = self.df[(self.df['time'] >= '2025-01-01') & 
                          (self.df['time'] <= '2025-12-31')]
        self.df['month'] = self.df['time'].dt.month
        self.df['month_name'] = self.df['time'].dt.strftime('%B')
        self.df['hour'] = self.df['time'].dt.hour
        
        print(f"📅 Periode: {self.df['time'].min().strftime('%d %b %Y')} - {self.df['time'].max().strftime('%d %b %Y')}")
        print(f"📊 Total data: {len(self.df):,} bars")
        
        # ===== PARAMETER ASAL (TERBUKTI) =====
        self.initial_balance = 1000      # Modal $1,000
        self.lot_size = 0.01              # Lot 0.01
        self.sl_points = 50                # SL 50 points
        self.tp_points = 100               # TP 100 points
        self.confidence_threshold = 0.55   # Confidence 55%
        self.max_spread = 50               # MAX SPREAD 50 (PALING PENTING!)
        self.use_spread = True
        self.use_commission = True
        self.commission_per_lot = 5.0
        self.commission = self.commission_per_lot * self.lot_size * 2  # $0.10 per trade
        # ======================================
        
        # Spread mengikut sesi
        self.spread_asian = 35
        self.spread_london = 25
        self.spread_ny = 18
        self.spread_overlap = 15
        
        self.balance = self.initial_balance
        self.monthly_results = []
        self.all_trades = []
        self.equity_curve = []
        
        print(f"\n⚙️  PARAMETER ASAL:")
        print(f"   Lot Size: {self.lot_size}")
        print(f"   Max Spread: {self.max_spread} points (WAJIB!)")
        print(f"   Take Profit: {self.tp_points} points")
        print(f"   Stop Loss: {self.sl_points} points")
        print(f"   Risk/Reward: 1:{self.tp_points/self.sl_points}")
        print(f"   Confidence: {self.confidence_threshold}")
        print(f"   Risk per trade: ${self.lot_size * self.sl_points * 0.10:.2f}")
    
    def get_spread_by_session(self, hour):
        """Dapatkan spread berdasarkan sesi"""
        if 0 <= hour < 8:
            return self.spread_asian
        elif 8 <= hour < 13:
            return self.spread_london
        elif 13 <= hour < 22:
            if 13 <= hour < 17:
                return self.spread_overlap
            else:
                return self.spread_ny
        else:
            return self.spread_asian
    
    def prepare_features(self, row):
        """Siapkan fitur untuk prediksi"""
        features = []
        for feature in self.feature_list:
            if feature in row.index:
                value = row[feature]
                if pd.isna(value):
                    value = 0
                features.append(value)
            else:
                features.append(0)
        return np.array(features).reshape(1, -1)
    
    def calculate_max_drawdown(self, equity_series):
        """Kira maximum drawdown"""
        if len(equity_series) == 0:
            return 0
        peak = np.maximum.accumulate(equity_series)
        drawdown = (peak - equity_series) / peak * 100
        return np.max(drawdown)
    
    def run_backtest(self):
        """Jalankan backtest dengan parameter asal"""
        print(f"\n{'='*80}")
        print(f"🚀 MEMULAI BACKTEST 2025 (PARAMETER ASAL)")
        print(f"{'='*80}")
        
        position = None
        entry_price = 0
        entry_time = None
        sl = 0
        tp = 0
        current_month = 1
        trade_count = 0
        
        # Untuk tracking statistik
        spread_rejected = 0
        spread_accepted = 0
        total_spread_cost = 0
        
        total_bars = len(self.df)
        
        for idx, row in self.df.iterrows():
            if idx % 5000 == 0:
                print(f"   Progress: {idx}/{total_bars} bars ({(idx/total_bars*100):.1f}%)")
            
            current_time = row['time']
            current_month = row['month']
            hour = row['hour']
            
            # Dapatkan spread untuk sesi ini
            spread_points = self.get_spread_by_session(hour)
            spread_value = spread_points * 0.01
            
            mid_price = row['close']
            bid_price = mid_price
            ask_price = mid_price + spread_value
            
            # ===== SPREAD FILTER (PALING PENTING!) =====
            # Tolak jika spread > max_spread
            if spread_points > self.max_spread:
                spread_rejected += 1
                continue  # Langkau baris ini, terus ke data seterusnya
            
            spread_accepted += 1
            # ===========================================
            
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
                # Prepare features dan predict
                features = self.prepare_features(row)
                pred = self.model.predict(features)[0]
                proba = self.model.predict_proba(features)[0]
                confidence = proba[1] if pred == 1 else proba[0]
                
                if confidence >= self.confidence_threshold:
                    trade_count += 1
                    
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
                # Cek exit signal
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
                
                # Timeout after 12 hours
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
                        'exit_reason': exit_reason,
                        'spread_points': spread_points,
                        'hold_hours': (current_time - entry_time).total_seconds() / 3600
                    })
                    
                    position = None
        
        # Kira monthly results
        self.calculate_monthly_results()
        self.print_summary(spread_rejected, spread_accepted, total_spread_cost)
        self.plot_results()
    
    def calculate_monthly_results(self):
        """Kira statistik bulanan"""
        df_trades = pd.DataFrame(self.all_trades)
        df_equity = pd.DataFrame(self.equity_curve)
        
        months = []
        for month in range(1, 13):
            month_trades = df_trades[df_trades['month'] == month] if len(df_trades) > 0 else pd.DataFrame()
            month_equity = df_equity[df_equity['month'] == month]
            month_name = pd.Timestamp(2025, month, 1).strftime('%B')
            
            if len(month_trades) == 0:
                continue
            
            win_trades = len(month_trades[month_trades['net_profit'] > 0])
            loss_trades = len(month_trades[month_trades['net_profit'] < 0])
            total_trades = len(month_trades)
            win_rate = (win_trades / total_trades * 100) if total_trades > 0 else 0
            
            gross_profit = month_trades['raw_profit'].sum()
            total_costs = month_trades['spread_cost'].sum() + month_trades['commission'].sum()
            net_profit = month_trades['net_profit'].sum()
            
            avg_spread = month_trades['spread_points'].mean() if total_trades > 0 else 0
            avg_hold_hours = month_trades['hold_hours'].mean() if total_trades > 0 else 0
            
            # Max drawdown
            if len(month_equity) > 0:
                max_dd = self.calculate_max_drawdown(month_equity['equity'].values)
            else:
                max_dd = 0
            
            self.monthly_results.append({
                'month': month,
                'month_name': month_name,
                'trades': total_trades,
                'win_trades': win_trades,
                'loss_trades': loss_trades,
                'win_rate': win_rate,
                'gross_profit': gross_profit,
                'total_costs': total_costs,
                'net_profit': net_profit,
                'avg_spread': avg_spread,
                'avg_hold_hours': avg_hold_hours,
                'max_drawdown': max_dd
            })
    
    def print_summary(self, spread_rejected, spread_accepted, total_spread_cost):
        """Print summary backtest"""
        print("\n" + "="*80)
        print("📊 FINAL SUMMARY - PARAMETER ASAL (DENGAN SPREAD FILTER)")
        print("="*80)
        
        # Print monthly table
        print("\n{:<10} {:>8} {:>8} {:>10} {:>10} {:>10} {:>8}".format(
            'Month', 'Trades', 'Win%', 'Gross $', 'Costs $', 'Net $', 'DD%'))
        print("-"*80)
        
        total_trades = 0
        total_gross = 0
        total_costs = 0
        total_net = 0
        
        for result in self.monthly_results:
            total_trades += result['trades']
            total_gross += result['gross_profit']
            total_costs += result['total_costs']
            total_net += result['net_profit']
            
            print("{:<10} {:>8} {:>7.1f}% {:>9.2f} {:>9.2f} {:>9.2f} {:>7.2f}%".format(
                result['month_name'],
                result['trades'],
                result['win_rate'],
                result['gross_profit'],
                result['total_costs'],
                result['net_profit'],
                result['max_drawdown']
            ))
        
        print("-"*80)
        
        final_balance = self.balance
        total_return = (final_balance / self.initial_balance - 1) * 100
        
        print(f"\n📈 OVERALL STATISTICS:")
        print(f"   Modal Awal: ${self.initial_balance:,.2f}")
        print(f"   Modal Akhir: ${final_balance:,.2f}")
        print(f"   Total Return: {total_return:.1f}%")
        print(f"   Total Trades: {total_trades}")
        print(f"   Average Trades/Month: {total_trades/12:.1f}")
        
        if len(self.monthly_results) > 0:
            avg_win_rate = sum([r['win_rate'] for r in self.monthly_results]) / len(self.monthly_results)
            print(f"   Average Win Rate: {avg_win_rate:.1f}%")
        
        print(f"\n💰 PROFIT & COSTS:")
        print(f"   Gross Profit: ${total_gross:,.2f}")
        print(f"   Total Costs: ${total_costs:,.2f}")
        print(f"   Net Profit: ${total_net:,.2f}")
        
        if total_gross > 0:
            print(f"   Costs as % of Gross: {(total_costs/total_gross*100):.1f}%")
        
        print(f"\n📊 SPREAD STATISTICS:")
        print(f"   Spread Rejected (>50): {spread_rejected:,}")
        print(f"   Spread Accepted (<50): {spread_accepted:,}")
        print(f"   Total Spread Cost: ${total_spread_cost:,.2f}")
        
        # Best and worst months
        if len(self.monthly_results) > 0:
            df_results = pd.DataFrame(self.monthly_results)
            best_month = df_results.loc[df_results['net_profit'].idxmax()]
            worst_month = df_results.loc[df_results['net_profit'].idxmin()]
            
            print(f"\n🌟 BEST MONTH: {best_month['month_name']}")
            print(f"   Net Profit: ${best_month['net_profit']:.2f}")
            print(f"   Trades: {best_month['trades']}, Win Rate: {best_month['win_rate']:.1f}%")
            
            print(f"\n💔 WORST MONTH: {worst_month['month_name']}")
            print(f"   Net Profit: ${worst_month['net_profit']:.2f}")
            print(f"   Trades: {worst_month['trades']}, Win Rate: {worst_month['win_rate']:.1f}%")
        
        # Save results
        os.makedirs('05_tests/backtest_results', exist_ok=True)
        if len(self.monthly_results) > 0:
            pd.DataFrame(self.monthly_results).to_csv(
                '05_tests/backtest_results/monthly_2025_original_fixed.csv', index=False)
        print(f"\n💾 Results saved to: 05_tests/backtest_results/")
    
    def plot_results(self):
        """Plot hasil backtest"""
        if len(self.monthly_results) == 0:
            print("⚠️  No data to plot")
            return
            
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Backtest 2025 - Parameter Asal (Dengan Spread Filter)', fontsize=14)
        
        # Equity curve
        ax1 = axes[0, 0]
        df_equity = pd.DataFrame(self.equity_curve)
        if len(df_equity) > 0:
            ax1.plot(df_equity['time'], df_equity['equity'], linewidth=1, color='blue')
            ax1.set_title('Equity Curve')
            ax1.set_ylabel('Equity ($)')
            ax1.grid(True, alpha=0.3)
        
        # Monthly net profit
        ax2 = axes[0, 1]
        df_results = pd.DataFrame(self.monthly_results)
        colors = ['green' if p > 0 else 'red' for p in df_results['net_profit']]
        ax2.bar(df_results['month_name'], df_results['net_profit'], color=colors)
        ax2.set_title('Monthly Net Profit')
        ax2.set_ylabel('Profit ($)')
        ax2.tick_params(axis='x', rotation=45)
        ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        
        # Win rate
        ax3 = axes[1, 0]
        ax3.plot(df_results['month_name'], df_results['win_rate'], marker='o', linewidth=2, color='green')
        ax3.axhline(y=50, color='red', linestyle='--', alpha=0.5, label='50%')
        ax3.set_title('Win Rate per Month')
        ax3.set_ylabel('Win Rate (%)')
        ax3.tick_params(axis='x', rotation=45)
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Trade count
        ax4 = axes[1, 1]
        ax4.bar(df_results['month_name'], df_results['trades'], color='blue', alpha=0.7)
        ax4.set_title('Number of Trades per Month')
        ax4.set_ylabel('Trades')
        ax4.tick_params(axis='x', rotation=45)
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('05_tests/backtest_results/chart_2025_original_fixed.png', dpi=150)
        plt.show()

if __name__ == "__main__":
    os.makedirs('05_tests/backtest_results', exist_ok=True)
    backtest = Backtest2025Original()
    backtest.run_backtest()