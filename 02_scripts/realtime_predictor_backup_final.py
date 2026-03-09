"""
AI GOLD SNIPER - REAL TIME PREDICTOR
Version: 4.0 (Live Trading Ready)
Parameter Optimum berdasarkan backtest 2025:
- max_spread = 80
- confidence_threshold = 0.58
- sl_points = 250
- tp_points = 500
- lot_size = 0.01
"""

import pandas as pd
import numpy as np
import MetaTrader5 as mt5
import joblib
import time
import json
import os
from datetime import datetime
import pytz
import warnings
warnings.filterwarnings('ignore')

# Import modul kita
from feature_engineering import create_features_for_ml
from communication import write_signal, clear_signal

class AIGoldSniper:
    """
    Main class untuk AI Gold Sniper - Versi Live Trading
    """
    
    def __init__(self, 
                 model_path='01_data/models/xgboost_gold_model.pkl',
                 features_path='01_data/models/feature_list.pkl',
                 scaler_path='01_data/models/scaler.pkl'):
        """
        Inisialisasi AI Gold Sniper dengan parameter optimum
        """
        print("\n" + "="*60)
        print("🤖 AI GOLD SNIPER - LIVE TRADING READY")
        print("="*60)
        print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Load model dan features
        print(f"\n📂 Loading model from: {model_path}")
        try:
            self.model = joblib.load(model_path)
            print("✅ Model loaded successfully")
        except FileNotFoundError:
            print(f"❌ Model file not found: {model_path}")
            print("⚠️  Cannot proceed without model")
            raise Exception("Model not found")
        
        print(f"\n📂 Loading features from: {features_path}")
        try:
            self.feature_list = joblib.load(features_path)
            print(f"✅ Loaded {len(self.feature_list)} features")
        except FileNotFoundError:
            print(f"❌ Features file not found: {features_path}")
            raise Exception("Features not found")
        
        # Load scaler jika ada
        try:
            self.scaler = joblib.load(scaler_path)
            print("✅ Scaler loaded successfully")
        except:
            self.scaler = None
            print("⚠️  No scaler found, using raw features")
        
        # Inisialisasi MT5
        print("\n📊 Connecting to MetaTrader 5...")
        if not mt5.initialize():
            print("❌ Failed to initialize MT5")
            raise Exception("MT5 initialization failed")
        
        # Check XAUUSD availability
        symbol_info = mt5.symbol_info("XAUUSD")
        if symbol_info is None:
            print("❌ XAUUSD not found in MT5")
            mt5.shutdown()
            raise Exception("XAUUSD not available")
        
        print(f"✅ MT5 connected - XAUUSD available")
        print(f"   Current Spread: {symbol_info.spread} points")
        print(f"   Digits: {symbol_info.digits}")
        
        # ===== PARAMETER OPTIMUM DARI BACKTEST =====
        # Berdasarkan backtest dengan max_spread=25, confidence=0.58
        self.confidence_threshold = 0.58      # Signal berkualiti tinggi
        self.min_time_between_signals = 300   # 5 minit antara signal
        self.last_signal_time = None
        self.signal_cooldown = 300             # 5 minit cooldown
        self.max_daily_trades = 20               # Max 20 trades sehari
        self.trades_today = 0
        self.current_date = datetime.now().date()
        
        # SAFETY PARAMETERS
        self.max_daily_loss = 50                # Stop kalau loss $50 (3% modal)
        self.max_consecutive_loss = 3           # Stop kalau loss 3 berturut-turut
        self.daily_loss = 0                      # Tracking loss hari ini
        self.consecutive_loss = 0                # Tracking loss berturut-turut
        self.last_trade_result = None            # Result trade terakhir
        
        # GOLD SPESIFIC PARAMETERS
        self.max_spread = 80                     # MAX SPREAD 25 (PENTING!)
        self.lot_size = 0.01                     # Lot size tetap 0.01
        self.sl_points = 250                      # SL 250 points
        self.tp_points = 500                      # TP 500 points
        self.min_atr_ratio = 0.5
        
        # Session times (GMT)
        self.sessions = {
            'london': (8, 17),
            'new_york': (13, 22),
            'asia': (0, 8)
        }
        # ===========================================
        
        print(f"\n⚙️  LIVE TRADING PARAMETERS:")
        print(f"   Confidence Threshold: {self.confidence_threshold}")
        print(f"   Max Spread: {self.max_spread} points")
        print(f"   Stop Loss: {self.sl_points} points")
        print(f"   Take Profit: {self.tp_points} points")
        print(f"   Risk/Reward: 1:{self.tp_points/self.sl_points}")
        print(f"   Lot Size: {self.lot_size}")
        print(f"   Max Daily Trades: {self.max_daily_trades}")
        print(f"   Max Daily Loss: ${self.max_daily_loss}")
        print(f"   Max Consecutive Loss: {self.max_consecutive_loss}")
        
        print("\n" + "="*60)
        print("✅ AI GOLD SNIPER - READY FOR LIVE TRADING")
        print("="*60 + "\n")
    
    # ==================== DATA FETCHING METHODS ====================
    
    def get_latest_data(self, bars=500):
        """
        Ambil data terbaru XAUUSD dari MT5
        """
        symbol = "XAUUSD"
        
        try:
            if not mt5.symbol_select(symbol, True):
                print(f"❌ Failed to select {symbol}")
                return None
            
            rates = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M5, 0, bars)
            
            if rates is None or len(rates) == 0:
                print(f"❌ No data received from MT5")
                return None
            
            df = pd.DataFrame(rates)
            df['time'] = pd.to_datetime(df['time'], unit='s')
            df.rename(columns={'tick_volume': 'volume'}, inplace=True)
            
            return df
            
        except Exception as e:
            print(f"❌ Error fetching data: {e}")
            return None
    
    # ==================== FEATURE PREPARATION ====================
    
    def prepare_features_for_prediction(self, df):
        """
        Siapkan fitur untuk prediksi dari data mentah
        """
        try:
            df_features = create_features_for_ml(df)
            
            if df_features is None or len(df_features) == 0:
                print("❌ Feature engineering failed")
                return None
            
            latest = df_features.iloc[-1:].copy()
            
            X = []
            missing_features = []
            
            for feature in self.feature_list:
                if feature in latest.columns:
                    value = latest[feature].values[0]
                    if pd.isna(value):
                        value = 0
                    X.append(value)
                else:
                    missing_features.append(feature)
                    X.append(0)
            
            if missing_features:
                print(f"⚠️  Missing {len(missing_features)} features")
            
            X = np.array(X).reshape(1, -1)
            
            if self.scaler is not None:
                X = self.scaler.transform(X)
            
            return X
                
        except Exception as e:
            print(f"❌ Error preparing features: {e}")
            return None
    
    # ==================== PREDICTION METHODS ====================
    
    def get_prediction(self):
        """
        Dapatkan prediksi dari model untuk kondisi terkini
        """
        try:
            df = self.get_latest_data(bars=200)
            if df is None:
                return None, 0
            
            X = self.prepare_features_for_prediction(df)
            if X is None:
                return None, 0
            
            prediction = self.model.predict(X)[0]
            proba = self.model.predict_proba(X)[0]
            confidence = proba[1] if prediction == 1 else proba[0]
            
            return prediction, confidence
                
        except Exception as e:
            print(f"❌ Error getting prediction: {e}")
            return None, 0
    
    # ==================== GOLD FILTERS ====================
    
    def is_london_session(self):
        """Cek sesi London"""
        try:
            gmt = pytz.timezone('GMT')
            current_time = datetime.now(gmt)
            current_hour = current_time.hour
            start, end = self.sessions['london']
            return start <= current_hour <= end
        except:
            return True
    
    def is_new_york_session(self):
        """Cek sesi New York"""
        try:
            gmt = pytz.timezone('GMT')
            current_time = datetime.now(gmt)
            current_hour = current_time.hour
            start, end = self.sessions['new_york']
            return start <= current_hour <= end
        except:
            return True
    
    def check_market_hours(self):
        """Cek jam pasar optimal"""
        is_london = self.is_london_session()
        is_ny = self.is_new_york_session()
        
        if is_london or is_ny:
            if is_london and is_ny:
                print("   🔥 Overlap Session: London + New York")
            elif is_london:
                print("   🇬🇧 London Session")
            elif is_ny:
                print("   🇺🇸 New York Session")
            return True
        else:
            print("   😴 Asian Session - Kurang cair")
            return False
    
    def check_volatility(self, df):
        """Cek kecukupan volatiliti"""
        try:
            if 'atr_14' not in df.columns:
                return True
            
            current_atr = df['atr_14'].iloc[-1]
            avg_atr = df['atr_14'].iloc[-20:].mean()
            min_atr = avg_atr * self.min_atr_ratio
            
            print(f"   📊 Current ATR: {current_atr:.2f}")
            print(f"   📊 Min Required: {min_atr:.2f}")
            
            if current_atr < min_atr:
                print(f"   ❌ Volatiliti terlalu rendah")
                return False
            
            print(f"   ✅ Volatiliti OK")
            return True
        except:
            return True
    
    def check_spread(self):
        """
        Cek spread tidak terlalu lebar
        MAX SPREAD = 25 (parameter paling penting!)
        """
        try:
            symbol_info = mt5.symbol_info("XAUUSD")
            if symbol_info is None:
                return False
            
            current_spread = symbol_info.spread
            print(f"   💰 Current spread: {current_spread} points")
            
            if current_spread > self.max_spread:
                print(f"   ❌ Spread terlalu lebar: {current_spread} > {self.max_spread}")
                return False
            
            print(f"   ✅ Spread OK (≤{self.max_spread})")
            return True
        except:
            return True
    
    def check_news_time(self):
        """Elakkan waktu berita penting"""
        try:
            gmt = pytz.timezone('GMT')
            current_time = datetime.now(gmt)
            
            # Elakkan Jumaat lepas 20:00 GMT
            if current_time.weekday() == 4 and current_time.hour >= 20:
                print("   ❌ Jumaat malam - elakkan trading")
                return False
            
            # Elakkan Isnin pagi sebelum 7 GMT
            if current_time.weekday() == 0 and current_time.hour < 7:
                print("   ❌ Isnin pagi - elakkan trading (price gap)")
                return False
            
            print("   ✅ No major news")
            return True
        except:
            return True
    
    def check_daily_limit(self):
        """Cek had trading harian"""
        today = datetime.now().date()
        
        if today != self.current_date:
            self.trades_today = 0
            self.daily_loss = 0
            self.consecutive_loss = 0
            self.current_date = today
            print("📅 New day - limits reset")
        
        print(f"   📊 Trades today: {self.trades_today}/{self.max_daily_trades}")
        print(f"   💸 Daily loss: ${self.daily_loss:.2f}/{self.max_daily_loss}")
        print(f"   📉 Consecutive loss: {self.consecutive_loss}/{self.max_consecutive_loss}")
        
        if self.trades_today >= self.max_daily_trades:
            print(f"   ❌ Had trading harian tercapai")
            return False
        
        if self.daily_loss >= self.max_daily_loss:
            print(f"   ❌ Had loss harian tercapai")
            return False
        
        if self.consecutive_loss >= self.max_consecutive_loss:
            print(f"   ❌ Had loss berturut-turut tercapai")
            return False
        
        print(f"   ✅ Had harian OK")
        return True
    
    def enhanced_should_trade(self, prediction, confidence, df):
        """
        Enhanced version dengan semua filter Gold dan safety
        """
        print("\n" + "="*60)
        print("🔍 GOLD FILTER & SAFETY CHECK")
        print("="*60)
        
        # 1. Confidence Check
        print(f"\n1. Confidence Check:")
        print(f"   Confidence: {confidence:.3f}")
        print(f"   Threshold: {self.confidence_threshold}")
        
        if confidence < self.confidence_threshold:
            print(f"   ❌ Confidence terlalu rendah")
            return False
        print(f"   ✅ Confidence OK")
        
        # 2. Market Hours
        print(f"\n2. Market Hours Check:")
        if not self.check_market_hours():
            return False
        
        # 3. Volatility
        print(f"\n3. Volatility Check:")
        if not self.check_volatility(df):
            return False
        
        # 4. Spread (PALING PENTING!)
        print(f"\n4. Spread Check:")
        if not self.check_spread():
            return False
        
        # 5. News Time
        print(f"\n5. News Time Check:")
        if not self.check_news_time():
            return False
        
        # 6. Daily Limits
        print(f"\n6. Daily Limits Check:")
        if not self.check_daily_limit():
            return False
        
        print("\n" + "="*60)
        print("✅ ALL CHECKS PASSED! SIGNAL VALID")
        print("="*60)
        return True
    
    # ==================== SIGNAL GENERATION ====================
    
    def update_trade_stats(self, profit):
        """
        Update statistik trading selepas exit
        """
        if profit > 0:
            self.consecutive_loss = 0
            print(f"   ✅ Trade WIN - Consecutive loss reset to 0")
        else:
            self.consecutive_loss += 1
            self.daily_loss += abs(profit)
            print(f"   ❌ Trade LOSS - Consecutive loss: {self.consecutive_loss}, Daily loss: ${self.daily_loss:.2f}")
    
    def generate_signal(self, prediction, confidence):
        """
        Generate sinyal trading dengan safety checks
        """
        # Safety checks sebelum trading
        if not self.check_daily_limit():
            print("\n⚠️  Daily limits reached. No trading.")
            return None
        
        action = "buy" if prediction == 1 else "sell"
        lot_size = self.lot_size
        
        # Adjust SL/TP based on volatility (optional)
        df = self.get_latest_data(bars=100)
        if df is not None and 'atr_14' in df.columns:
            current_atr = df['atr_14'].iloc[-1]
            # Guna ATR untuk adjust, tapi kekal dalam range
            atr_sl = int(current_atr * 2)
            atr_tp = int(current_atr * 4)
            sl_points = max(min(atr_sl, 150), 80)  # antara 80-150
            tp_points = max(min(atr_tp, 300), 160)  # antara 160-300
        else:
            sl_points = self.sl_points
            tp_points = self.tp_points
        
        # Tulis sinyal ke file
        signal_id = write_signal(
            action=action,
            lot_size=round(lot_size, 2),
            sl_points=sl_points,
            tp_points=tp_points
        )
        
        # Update tracking
        self.last_signal_time = time.time()
        self.trades_today += 1
        
        print(f"\n📤 SIGNAL GENERATED:")
        print(f"   Action: {action.upper()}")
        print(f"   Confidence: {confidence:.3f}")
        print(f"   Lot Size: {lot_size:.2f}")
        print(f"   SL: {sl_points} points, TP: {tp_points} points")
        print(f"   Signal ID: {signal_id}")
        print(f"   Trades Today: {self.trades_today}/{self.max_daily_trades}")
        print(f"   Daily Loss: ${self.daily_loss:.2f}/{self.max_daily_loss}")
        
        # Log signal
        self.log_signal(action, confidence, lot_size, signal_id)
        
        return signal_id
    
    def log_signal(self, action, confidence, lot_size, signal_id):
        """
        Log signal ke file untuk analisis
        """
        log_file = "05_tests/logs/trading_log.csv"
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        
        tick = mt5.symbol_info_tick("XAUUSD")
        price = tick.ask if action == 'buy' else tick.bid
        
        log_data = {
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'signal_id': signal_id,
            'action': action,
            'confidence': confidence,
            'lot_size': lot_size,
            'price': price,
            'trades_today': self.trades_today,
            'daily_loss': self.daily_loss,
            'consecutive_loss': self.consecutive_loss
        }
        
        df_log = pd.DataFrame([log_data])
        if os.path.exists(log_file):
            df_log.to_csv(log_file, mode='a', header=False, index=False)
        else:
            df_log.to_csv(log_file, index=False)
    
    # ==================== MAIN LOOP ====================
    
    def run_once(self):
        """
        Jalankan satu siklus prediksi
        """
        print(f"\n{'='*60}")
        print(f"🔄 PREDICTION CYCLE - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"{'='*60}")
        
        try:
            # Update date untuk reset harian
            today = datetime.now().date()
            if today != self.current_date:
                self.trades_today = 0
                self.daily_loss = 0
                self.consecutive_loss = 0
                self.current_date = today
                print("📅 New day - limits reset")
            
            # Dapatkan prediksi
            prediction, confidence = self.get_prediction()
            
            if prediction is None:
                print("❌ Failed to get prediction")
                return
            
            print(f"\n📈 Prediction Result:")
            print(f"   Direction: {'BUY 📈' if prediction == 1 else 'SELL 📉'}")
            print(f"   Confidence: {confidence:.3f} ({confidence*100:.1f}%)")
            
            # Dapatkan market info
            df = self.get_latest_data(bars=200)
            tick = mt5.symbol_info_tick("XAUUSD")
            if tick:
                spread = (tick.ask - tick.bid) / mt5.symbol_info('XAUUSD').point
                print(f"\n💰 Current Market:")
                print(f"   Bid: {tick.bid:.2f}")
                print(f"   Ask: {tick.ask:.2f}")
                print(f"   Spread: {spread:.0f} points")
            
            # Apply all filters
            if self.enhanced_should_trade(prediction, confidence, df):
                signal_id = self.generate_signal(prediction, confidence)
                if signal_id:
                    print(f"\n✅ SIGNAL SENT SUCCESSFULLY!")
            else:
                print(f"\n❌ No trade signal generated - filters not passed")
                
        except Exception as e:
            print(f"\n❌ Error in prediction cycle: {e}")
            import traceback
            traceback.print_exc()
    
    def run_forever(self, interval_minutes=5):
        """
        Jalankan terus menerus dengan interval tertentu
        """
        print(f"\n{'='*60}")
        print(f"🚀 AI GOLD SNIPER - STARTING LIVE TRADING")
        print(f"{'='*60}")
        print(f"\n📋 Live Trading Configuration:")
        print(f"   Check Interval: {interval_minutes} minutes")
        print(f"   Confidence Threshold: {self.confidence_threshold}")
        print(f"   Max Spread: {self.max_spread} points")
        print(f"   SL/TP: {self.sl_points}/{self.tp_points}")
        print(f"   Max Daily Trades: {self.max_daily_trades}")
        print(f"   Max Daily Loss: ${self.max_daily_loss}")
        print(f"   Max Consecutive Loss: {self.max_consecutive_loss}")
        print(f"\n⏰ Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"\n{'='*60}")
        print(f"Press Ctrl+C to stop")
        print(f"{'='*60}\n")
        
        cycle_count = 0
        
        while True:
            try:
                cycle_count += 1
                print(f"\n{'='*60}")
                print(f"📊 CYCLE #{cycle_count}")
                print(f"{'='*60}")
                
                self.run_once()
                
                print(f"\n⏳ Waiting {interval_minutes} minutes until next cycle...")
                print(f"   Next check at: {datetime.fromtimestamp(time.time() + interval_minutes*60).strftime('%H:%M:%S')}")
                time.sleep(interval_minutes * 60)
                
            except KeyboardInterrupt:
                print(f"\n\n{'='*60}")
                print(f"🛑 AI GOLD SNIPER - STOPPED BY USER")
                print(f"{'='*60}")
                print(f"\n📊 Session Summary:")
                print(f"   Total Cycles: {cycle_count}")
                print(f"   Trades Today: {self.trades_today}")
                print(f"   Daily Loss: ${self.daily_loss:.2f}")
                print(f"   End Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
                break
                
            except Exception as e:
                print(f"\n❌ Unexpected error: {e}")
                print(f"⏳ Waiting 1 minute before retry...")
                time.sleep(60)
    
    def cleanup(self):
        """
        Cleanup resources sebelum shutdown
        """
        print(f"\n🧹 Cleaning up resources...")
        mt5.shutdown()
        print(f"✅ MT5 disconnected")
        print(f"✅ Cleanup complete")

# ==================== MAIN EXECUTION ====================

if __name__ == "__main__":
    """
    Entry point untuk menjalankan AI Gold Sniper Live Trading
    """
    import argparse
    
    parser = argparse.ArgumentParser(description='AI Gold Sniper - Live Trading')
    parser.add_argument('--interval', type=int, default=5,
                       help='Check interval in minutes (default: 5)')
    parser.add_argument('--once', action='store_true',
                       help='Run only once then exit')
    
    args = parser.parse_args()
    
    sniper = None
    try:
        sniper = AIGoldSniper()
        
        if args.once:
            print("\n🔄 Running single prediction cycle...")
            sniper.run_once()
        else:
            sniper.run_forever(interval_minutes=args.interval)
            
    except KeyboardInterrupt:
        print(f"\n\n👋 Shutting down gracefully...")
    except Exception as e:
        print(f"\n❌ Fatal error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        if sniper:
            sniper.cleanup()
        
    print(f"\n{'='*60}")
    print(f"👋 AI GOLD SNIPER - SHUTDOWN COMPLETE")
    print(f"{'='*60}\n")