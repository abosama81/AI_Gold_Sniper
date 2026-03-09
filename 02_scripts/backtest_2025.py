"""
AI GOLD SNIPER - BACKTEST 2025 (JANUARI - DESEMBER)
Analisis performa bulan-by-bulan
"""

import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import os
from datetime import datetime
import seaborn as sns
from tabulate import tabulate

class Backtest2025:
    def __init__(self, 
                 model_path='01_data/models/xgboost_gold_model.pkl',
                 features_path='01_data/models/feature_list.pkl',
                 data_path='01_data/processed/gold_features.csv'):
        
        print("="*70)
        print("📊 AI GOLD SNIPER - BACKTEST 2025 (JANUARI - DESEMBER)")
        print("="*70)
        
        # Load model dan features
        print("\n📂 Loading model...")
        self.model = joblib.load(model_path)
        self.feature_list = joblib.load(features_path)
        print(f"✅ Model loaded: {len(self.feature_list)} features")
        
        # Load data
        print("\n📂 Loading data...")
        self.df = pd.read_csv(data_path)
        self.df['time'] = pd.to_datetime(self.df['time'])
        
        # Filter data 2025
        self.df = self.df[(self.df['time'] >= '2025-01-01') & 
                          (self.df['time'] <= '2025-12-31')]
        
        # Extract month
        self.df['month'] = self.df['time'].dt.month
        self.df['month_name'] = self.df['time'].dt.strftime('%B')
        
        print(f"\n📅 Periode: 1 Jan 2025 - 31 Des 2025")
        print(f"📊 Total data: {len(self.df):,} bars (M5)")
        print(f"📆 Total bulan: {self.df['month'].nunique()}")
        
        # Parameter trading
        self.initial_balance = 1000
        self.lot_size = 0.03
        self.sl_points = 500   # 50 pips (XAUUSD: 500 points = 50 pips)
        self.tp_points = 1000  # 100 pips
        self.confidence_threshold = 0.52  # Sesuai dengan model Anda
        
        # Results storage
        self.monthly_results = []
        self.all_trades = []
        
    def prepare_features(self, row):
        """
        Siapkan fitur untuk prediksi dari satu baris data
        """
        features = []
        missing = 0
        
        for feature in self.feature_list:
            if feature in row.index:
                value = row[feature]
                if pd.isna(value):
                    value = 0
                    missing += 1
                features.append(value)
            else:
                features.append(0)
                missing += 1
        
        return np.array(features).reshape(1, -1), missing
    
    def run_month_backtest(self, month_data, month_num, month_name):
        """
        Jalankan backtest untuk satu bulan
        """
        print(f"\n{'='*50}")
        print(f"📅 BACKTEST: {month_name} 2025")
        print(f"{'='*50}")
        
        balance = self.initial_balance
        trades = []
        equity_curve = []
        
        # Reset untuk bulan ini
        position = None
        entry_price = 0
        entry_time = None
        
        for idx, row in month_data.iterrows():
            current_price = row['close']
            current_time = row['time']
            
            # Hitung equity
            current_equity = balance
            if position == 'buy':
                current_equity = balance + (current_price - entry_price) * 100 * self.lot_size
            elif position == 'sell':
                current_equity = balance + (entry_price - current_price) * 100 * self.lot_size
            
            equity_curve.append({
                'time': current_time,
                'equity': current_equity,
                'balance': balance,
                'position': position if position else 'none'
            })
            
            # Jika tidak ada posisi, cari sinyal
            if position is None:
                # Prepare features
                features, missing = self.prepare_features(row)
                
                # Prediksi
                pred = self.model.predict(features)[0]
                proba = self.model.predict_proba(features)[0]
                confidence = proba[1] if pred == 1 else proba[0]
                
                # Cek confidence threshold
                if confidence >= self.confidence_threshold:
                    # Entry signal
                    if pred == 1:  # BUY
                        position = 'buy'
                        entry_price = current_price
                        entry_time = current_time
                        sl = entry_price - self.sl_points * 0.01  # Convert points to price
                        tp = entry_price + self.tp_points * 0.01
                        
                        print(f"\n📈 BUY SIGNAL at {current_time}")
                        print(f"   Price: {entry_price:.2f}, Confidence: {confidence:.3f}")
                        
                    else:  # SELL
                        position = 'sell'
                        entry_price = current_price
                        entry_time = current_time
                        sl = entry_price + self.sl_points * 0.01
                        tp = entry_price - self.tp_points * 0.01
                        
                        print(f"\n📉 SELL SIGNAL at {current_time}")
                        print(f"   Price: {entry_price:.2f}, Confidence: {confidence:.3f}")
            
            # Jika ada posisi, cek SL/TP
            else:
                exit_signal = False
                exit_reason = ""
                exit_price = current_price
                
                if position == 'buy':
                    # Cek TP
                    if current_price >= tp:
                        exit_signal = True
                        exit_reason = "TP"
                        exit_price = tp
                    # Cek SL
                    elif current_price <= sl:
                        exit_signal = True
                        exit_reason = "SL"
                        exit_price = sl
                
                elif position == 'sell':
                    # Cek TP
                    if current_price <= tp:
                        exit_signal = True
                        exit_reason = "TP"
                        exit_price = tp
                    # Cek SL
                    elif current_price >= sl:
                        exit_signal = True
                        exit_reason = "SL"
                        exit_price = sl
                
                # Cek juga batas waktu (maksimal 12 jam = 144 candle M5)
                if entry_time and (current_time - entry_time).total_seconds() > 12 * 3600:
                    exit_signal = True
                    exit_reason = "TIME_OUT"
                    exit_price = current_price
                
                if exit_signal:
                    # Hitung profit
                    if position == 'buy':
                        profit = (exit_price - entry_price) * 100 * self.lot_size
                    else:  # sell
                        profit = (entry_price - exit_price) * 100 * self.lot_size
                    
                    balance += profit
                    
                    # Record trade
                    trade = {
                        'date': entry_time,
                        'exit_date': current_time,
                        'type': position.upper(),
                        'entry': entry_price,
                        'exit': exit_price,
                        'profit': profit,
                        'balance': balance,
                        'exit_reason': exit_reason
                    }
                    trades.append(trade)
                    
                    print(f"   🏁 EXIT at {current_time}: {exit_reason}")
                    print(f"   Profit: ${profit:.2f}, New Balance: ${balance:.2f}")
                    
                    # Reset position
                    position = None
                    entry_price = 0
                    entry_time = None
        
        # Close any open position at month end
        if position is not None:
            if position == 'buy':
                profit = (current_price - entry_price) * 100 * self.lot_size
            else:
                profit = (entry_price - current_price) * 100 * self.lot_size
            
            balance += profit
            
            trade = {
                'date': entry_time,
                'exit_date': current_time,
                'type': position.upper(),
                'entry': entry_price,
                'exit': current_price,
                'profit': profit,
                'balance': balance,
                'exit_reason': 'MONTH_END'
            }
            trades.append(trade)
            
            print(f"\n🏁 Position closed at month end")
            print(f"   Profit: ${profit:.2f}, Final Balance: ${balance:.2f}")
        
        # Calculate monthly statistics
        if trades:
            df_trades = pd.DataFrame(trades)
            total_profit = df_trades['profit'].sum()
            win_trades = len(df_trades[df_trades['profit'] > 0])
            loss_trades = len(df_trades[df_trades['profit'] < 0])
            win_rate = (win_trades / len(trades)) * 100 if len(trades) > 0 else 0
            avg_profit = df_trades['profit'].mean()
            max_profit = df_trades['profit'].max()
            max_loss = df_trades['profit'].min()
            
            # Calculate max drawdown
            equity_df = pd.DataFrame(equity_curve)
            equity_df['peak'] = equity_df['equity'].cummax()
            equity_df['drawdown'] = (equity_df['peak'] - equity_df['equity']) / equity_df['peak'] * 100
            max_drawdown = equity_df['drawdown'].max()
        else:
            total_profit = 0
            win_trades = 0
            loss_trades = 0
            win_rate = 0
            avg_profit = 0
            max_profit = 0
            max_loss = 0
            max_drawdown = 0
        
        # Store results
        monthly_result = {
            'month': month_num,
            'month_name': month_name,
            'trades': len(trades),
            'win_trades': win_trades,
            'loss_trades': loss_trades,
            'win_rate': win_rate,
            'total_profit': total_profit,
            'final_balance': balance,
            'return_pct': ((balance - self.initial_balance) / self.initial_balance) * 100,
            'avg_profit': avg_profit,
            'max_profit': max_profit,
            'max_loss': max_loss,
            'max_drawdown': max_drawdown
        }
        
        # Print monthly summary
        print(f"\n📊 SUMMARY {month_name} 2025:")
        print(f"   Trades: {len(trades)} (Win: {win_trades}, Loss: {loss_trades})")
        print(f"   Win Rate: {win_rate:.1f}%")
        print(f"   Total Profit: ${total_profit:.2f}")
        print(f"   Return: {monthly_result['return_pct']:.2f}%")
        print(f"   Max Drawdown: {max_drawdown:.2f}%")
        
        return monthly_result, trades, equity_curve
    
    def run_all_months(self):
        """
        Jalankan backtest untuk semua bulan di 2025
        """
        print("\n" + "="*70)
        print("🚀 MEMULAI BACKTEST 2025")
        print("="*70)
        
        months = {
            1: 'January', 2: 'February', 3: 'March', 4: 'April',
            5: 'May', 6: 'June', 7: 'July', 8: 'August',
            9: 'September', 10: 'October', 11: 'November', 12: 'December'
        }
        
        all_equity = []
        
        for month_num in range(1, 13):
            # Filter data untuk bulan ini
            month_data = self.df[self.df['month'] == month_num].copy()
            
            if len(month_data) == 0:
                print(f"\n⚠️  No data for {months[month_num]} 2025")
                continue
            
            # Reset balance untuk bulan baru (mulai dari 10,000 lagi)
            self.initial_balance = 1000
            
            # Run backtest
            result, trades, equity = self.run_month_backtest(
                month_data, month_num, months[month_num]
            )
            
            # Store results
            self.monthly_results.append(result)
            self.all_trades.extend(trades)
            
            # Store equity curve with month info
            for eq in equity:
                eq['month'] = month_num
                eq['month_name'] = months[month_num]
            all_equity.extend(equity)
        
        self.equity_df = pd.DataFrame(all_equity)
        
        # Print final summary
        self.print_summary()
        self.plot_results()
        
        return self.monthly_results
    
    def print_summary(self):
        """
        Print summary semua bulan
        """
        print("\n" + "="*70)
        print("📊 FINAL SUMMARY - BACKTEST 2025")
        print("="*70)
        
        # Create DataFrame for results
        df_results = pd.DataFrame(self.monthly_results)
        
        # Print table
        table_data = []
        for _, row in df_results.iterrows():
            table_data.append([
                row['month_name'],
                row['trades'],
                f"{row['win_rate']:.1f}%",
                f"${row['total_profit']:.2f}",
                f"{row['return_pct']:.2f}%",
                f"{row['max_drawdown']:.2f}%"
            ])
        
        print(tabulate(table_data, 
                      headers=['Month', 'Trades', 'Win Rate', 'Profit', 'Return', 'Max DD'],
                      tablefmt='grid'))
        
        # Overall statistics
        print("\n📈 OVERALL STATISTICS 2025:")
        print(f"   Total Months: {len(df_results)}")
        print(f"   Total Trades: {df_results['trades'].sum()}")
        print(f"   Average Trades/Month: {df_results['trades'].mean():.1f}")
        print(f"   Average Win Rate: {df_results['win_rate'].mean():.1f}%")
        print(f"   Total Profit (if compounded): ${df_results['total_profit'].sum():.2f}")
        
        # Best and worst months
        best_month = df_results.loc[df_results['total_profit'].idxmax()]
        worst_month = df_results.loc[df_results['total_profit'].idxmin()]
        
        print(f"\n🌟 BEST MONTH: {best_month['month_name']}")
        print(f"   Profit: ${best_month['total_profit']:.2f} ({best_month['return_pct']:.1f}%)")
        print(f"   Trades: {best_month['trades']}, Win Rate: {best_month['win_rate']:.1f}%")
        
        print(f"\n💔 WORST MONTH: {worst_month['month_name']}")
        print(f"   Profit: ${worst_month['total_profit']:.2f} ({worst_month['return_pct']:.1f}%)")
        print(f"   Trades: {worst_month['trades']}, Win Rate: {worst_month['win_rate']:.1f}%")
        
        # Profitable months
        profitable_months = len(df_results[df_results['total_profit'] > 0])
        print(f"\n✅ Profitable Months: {profitable_months}/12 ({profitable_months/12*100:.1f}%)")
        
        # Save results to CSV
        df_results.to_csv('05_tests/backtest_results/monthly_results_2025.csv', index=False)
        print(f"\n💾 Results saved to: 05_tests/backtest_results/monthly_results_2025.csv")
    
    def plot_results(self):
        """
        Plot hasil backtest
        """
        # Create figure with subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('AI Gold Sniper - Backtest 2025 Results', fontsize=16)
        
        # 1. Monthly Profit Bar Chart
        ax1 = axes[0, 0]
        df_results = pd.DataFrame(self.monthly_results)
        colors = ['green' if x > 0 else 'red' for x in df_results['total_profit']]
        ax1.bar(df_results['month_name'], df_results['total_profit'], color=colors)
        ax1.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax1.set_title('Monthly Profit/Loss')
        ax1.set_ylabel('Profit ($)')
        ax1.tick_params(axis='x', rotation=45)
        
        # 2. Win Rate per Month
        ax2 = axes[0, 1]
        ax2.plot(df_results['month_name'], df_results['win_rate'], marker='o', linewidth=2)
        ax2.axhline(y=50, color='red', linestyle='--', alpha=0.5, label='50%')
        ax2.set_title('Win Rate per Month')
        ax2.set_ylabel('Win Rate (%)')
        ax2.tick_params(axis='x', rotation=45)
        ax2.legend()
        
        # 3. Number of Trades per Month
        ax3 = axes[1, 0]
        ax3.bar(df_results['month_name'], df_results['trades'], color='blue', alpha=0.7)
        ax3.set_title('Number of Trades per Month')
        ax3.set_ylabel('Trades')
        ax3.tick_params(axis='x', rotation=45)
        
        # 4. Equity Curve (All months combined)
        ax4 = axes[1, 1]
        if len(self.equity_df) > 0:
            # Calculate cumulative equity
            self.equity_df['cumulative'] = 10000 + self.equity_df['equity'] - 10000
            ax4.plot(self.equity_df['time'], self.equity_df['cumulative'], linewidth=1, color='blue')
            ax4.set_title('Combined Equity Curve')
            ax4.set_ylabel('Equity ($)')
            ax4.set_xlabel('Date')
            ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('05_tests/backtest_results/backtest_2025_chart.png', dpi=150)
        plt.show()
        
        print(f"\n💾 Chart saved to: 05_tests/backtest_results/backtest_2025_chart.png")

# ==================== MAIN EXECUTION ====================

if __name__ == "__main__":
    # Buat folder untuk hasil
    os.makedirs('05_tests/backtest_results', exist_ok=True)
    
    # Jalankan backtest
    backtest = Backtest2025()
    results = backtest.run_all_months()
    
    print("\n" + "="*70)
    print("✅ BACKTEST 2025 SELESAI!")
    print("="*70)