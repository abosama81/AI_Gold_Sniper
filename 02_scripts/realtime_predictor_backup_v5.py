"""
AI GOLD SNIPER - REAL TIME PREDICTOR
Version: 6.0 (Dengan Tracking Profit/Loss)
Parameter optimum berdasarkan backtest:
- confidence_threshold = 0.58
- max_spread = 80
- sl_points = 250
- tp_points = 500
- lot_size = 0.01
"""

import pandas as pd
import numpy as np
import MetaTrader5 as mt5
import joblib
import time
import os
from datetime import datetime, timedelta  # TAMBAH timedelta
import pytz
import warnings
warnings.filterwarnings('ignore')

# Import modul kita
from feature_engineering import create_features_for_ml

class AIGoldSniper:
    """
    Main class untuk AI Gold Sniper - Final Version dengan Tracking Profit/Loss
    """
    
    def __init__(self, 
                 model_path='01_data/models/xgboost_gold_model.pkl',
                 features_path='01_data/models/feature_list.pkl'):
        """
        Inisialisasi AI Gold Sniper dengan parameter optimum
        """
        print("\n" + "="*60)
        print("🤖 AI GOLD SNIPER - VERSION 6.0 (Dengan Tracking)")
        print("="*60)
        print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Load model dan features
        print(f"\n📂 Loading model from: {model_path}")
        try:
            self.model = joblib.load(model_path)
            print("✅ Model loaded successfully")
        except FileNotFoundError:
            print(f"❌ Model file not found: {model_path}")
            raise Exception("Model not found")
        
        print(f"\n📂 Loading features from: {features_path}")
        try:
            self.feature_list = joblib.load(features_path)
            print(f"✅ Loaded {len(self.feature_list)} features")
        except FileNotFoundError:
            print(f"❌ Features file not found: {features_path}")
            raise Exception("Features not found")
        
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
        self.confidence_threshold = 0.58      # Signal berkualiti tinggi
        self.min_time_between_signals = 300   # 5 minit antara signal
        self.last_signal_time = None
        self.max_daily_trades = 8               # Max 8 trades sehari
        self.trades_today = 0
        self.current_date = datetime.now().date()
        
        # SAFETY PARAMETERS
        self.max_daily_loss = 50                # Stop kalau loss $50 (5% modal)
        self.max_consecutive_loss = 3           # Stop kalau loss 3 berturut-turut
        self.daily_loss = 0                      # Tracking loss hari ini
        self.consecutive_loss = 0                # Tracking loss berturut-turut
        
        # GOLD SPESIFIC PARAMETERS
        self.max_spread = 80                     # Max spread 80 points
        self.lot_size = 0.01                     # Lot size tetap 0.01
        self.sl_points = 250                      # SL 250 points (25 pips)
        self.tp_points = 500                      # TP 500 points (50 pips)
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
        print(f"   Risk/Reward: 1:{self.tp_points/self.sl_points:.1f}")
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
            for feature in self.feature_list:
                if feature in latest.columns:
                    value = latest[feature].values[0]
                    if pd.isna(value):
                        value = 0
                    X.append(value)
                else:
                    X.append(0)
            
            X = np.array(X).reshape(1, -1)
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
                return None, 0, None
            
            X = self.prepare_features_for_prediction(df)
            if X is None:
                return None, 0, None
            
            prediction = self.model.predict(X)[0]
            proba = self.model.predict_proba(X)[0]
            confidence = proba[1] if prediction == 1 else proba[0]
            
            return prediction, confidence, df
                
        except Exception as e:
            print(f"❌ Error getting prediction: {e}")
            return None, 0, None
    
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
                print("   🔥 Overlap Session: London + New York (MOST ACTIVE!)")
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
    
    def should_trade(self, prediction, confidence, df):
        """
        Semua filter Gold dan safety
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
        
        # 4. Spread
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
        print("✅ ALL CHECKS PASSED! READY TO TRADE")
        print("="*60)
        return True
    
    # ==================== ORDER EXECUTION ====================
    
    def execute_order(self, action):
        """
        Execute order terus ke MT5 tanpa file
        """
        symbol = "XAUUSD"
        lot = self.lot_size
        
        # Dapatkan info symbol
        symbol_info = mt5.symbol_info(symbol)
        if symbol_info is None:
            print(f"❌ {symbol} not found")
            return None
        
        point = symbol_info.point
        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            print("❌ Failed to get tick")
            return None
        
        # Sediakan request berdasarkan action
        if action == "buy":
            price = tick.ask
            order_type = mt5.ORDER_TYPE_BUY
            sl = price - self.sl_points * point
            tp = price + self.tp_points * point
        else:  # sell
            price = tick.bid
            order_type = mt5.ORDER_TYPE_SELL
            sl = price + self.sl_points * point
            tp = price - self.tp_points * point
        
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": lot,
            "type": order_type,
            "price": price,
            "sl": sl,
            "tp": tp,
            "deviation": 10,
            "magic": 202403,
            "comment": f"AI Gold Sniper {action.upper()}",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        
        # Hantar order
        print(f"\n📤 EXECUTING {action.upper()} ORDER:")
        print(f"   Price: {price:.2f}")
        print(f"   SL: {sl:.2f} ({self.sl_points} points)")
        print(f"   TP: {tp:.2f} ({self.tp_points} points)")
        print(f"   Lot: {lot}")
        
        result = mt5.order_send(request)
        
        if result.retcode == mt5.TRADE_RETCODE_DONE:
            print(f"✅ ORDER SUCCESS! Ticket: {result.order}")
            self.trades_today += 1
            self.last_signal_time = time.time()
            
            # Log trade
            self.log_trade(action, result.order, price)
            
            return result.order
        else:
            print(f"❌ ORDER FAILED. Error code: {result.retcode}")
            print(f"   Check error: https://www.mql5.com/en/docs/constants/errorswarnings/enum_trade_return_codes")
            return None
    
    def log_trade(self, action, ticket, price):
        """
        Log signal ke file untuk rekod
        """
        log_file = "05_tests/logs/trading_log.csv"
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        
        log_data = {
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'action': action,
            'ticket': ticket,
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
        
        print(f"📝 Trade logged to: {log_file}")
    
    # ================ FUNGSI BARU UNTUK TRACKING POSITION ================
    
    def monitor_positions(self):
        """
        Monitor semua position terbuka dan rekod bila closed
        Panggil fungsi ni dalam setiap cycle
        """
        try:
            # Dapatkan semua position yang masih terbuka
            positions = mt5.positions_get(symbol="XAUUSD")
            
            if positions is None:
                return
            
            # Check setiap position
            for pos in positions:
                # Kalau position ni dari EA kita (MagicNumber)
                if pos.magic == 202403:
                    ticket = pos.ticket
                    
                    # Check sama ada position ni dah direkod dalam file tracking
                    if not self.is_position_tracked(ticket):
                        # Kalau belum, rekod position baru
                        self.track_position(ticket, pos)
            
            # Check closed positions dari history
            self.check_closed_positions()
            
        except Exception as e:
            print(f"Error monitoring positions: {e}")

    def is_position_tracked(self, ticket):
        """
        Check sama ada ticket dah direkod dalam tracking file
        """
        tracking_file = "05_tests/logs/positions_tracking.csv"
        
        if not os.path.exists(tracking_file):
            return False
        
        try:
            df = pd.read_csv(tracking_file)
            return ticket in df['ticket'].values
        except:
            return False

    def track_position(self, ticket, pos):
        """
        Rekod position baru dalam tracking file
        """
        tracking_file = "05_tests/logs/positions_tracking.csv"
        os.makedirs(os.path.dirname(tracking_file), exist_ok=True)
        
        # Data position
        data = {
            'ticket': ticket,
            'entry_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'action': 'buy' if pos.type == mt5.ORDER_TYPE_BUY else 'sell',
            'entry_price': pos.price_open,
            'lot_size': pos.volume,
            'sl': pos.sl,
            'tp': pos.tp,
            'status': 'open'
        }
        
        df = pd.DataFrame([data])
        
        # Append atau create baru
        if os.path.exists(tracking_file):
            df.to_csv(tracking_file, mode='a', header=False, index=False)
        else:
            df.to_csv(tracking_file, index=False)
        
        print(f"📝 Position {ticket} tracked")

    def check_closed_positions(self):
        """
        Check position yang dah closed dan rekod profit/loss
        """
        tracking_file = "05_tests/logs/positions_tracking.csv"
        closed_log_file = "05_tests/logs/closed_positions.csv"
        
        if not os.path.exists(tracking_file):
            return
        
        # Baca tracking file
        df_tracking = pd.read_csv(tracking_file)
        
        # Cari position yang masih 'open'
        open_positions = df_tracking[df_tracking['status'] == 'open']
        
        for _, row in open_positions.iterrows():
            ticket = row['ticket']
            
            # Check dalam history MT5
            history = mt5.history_deals_get(
                datetime.now() - timedelta(days=7),  # Last 7 days
                datetime.now()
            )
            
            if history:
                for deal in history:
                    if deal.order == ticket:  # Deal untuk position ni
                        # Position dah closed
                        profit = deal.profit
                        
                        # Update tracking file
                        df_tracking.loc[df_tracking['ticket'] == ticket, 'status'] = 'closed'
                        df_tracking.loc[df_tracking['ticket'] == ticket, 'exit_time'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                        df_tracking.loc[df_tracking['ticket'] == ticket, 'exit_price'] = deal.price
                        df_tracking.loc[df_tracking['ticket'] == ticket, 'profit'] = profit
                        
                        # Save updated tracking
                        df_tracking.to_csv(tracking_file, index=False)
                        
                        # Log ke closed positions file
                        closed_data = {
                            'ticket': ticket,
                            'entry_time': row['entry_time'],
                            'exit_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                            'action': row['action'],
                            'entry_price': row['entry_price'],
                            'exit_price': deal.price,
                            'lot_size': row['lot_size'],
                            'profit': profit
                        }
                        
                        df_closed = pd.DataFrame([closed_data])
                        
                        if os.path.exists(closed_log_file):
                            df_closed.to_csv(closed_log_file, mode='a', header=False, index=False)
                        else:
                            df_closed.to_csv(closed_log_file, index=False)
                        
                        # Update daily loss tracking
                        if profit < 0:
                            self.daily_loss += abs(profit)
                            self.consecutive_loss += 1
                            print(f"❌ Position {ticket} CLOSED with LOSS: ${profit:.2f}")
                        else:
                            self.consecutive_loss = 0
                            print(f"✅ Position {ticket} CLOSED with PROFIT: ${profit:.2f}")
                        
                        print(f"   Daily loss now: ${self.daily_loss:.2f}")
                        
                        break
    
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
            
            # PANGGIL FUNGSI MONITOR POSITIONS (TAMBAHAN)
            self.monitor_positions()
            
            # Dapatkan prediksi
            prediction, confidence, df = self.get_prediction()
            
            if prediction is None:
                print("❌ Failed to get prediction")
                return
            
            action = "buy" if prediction == 1 else "sell"
            print(f"\n📈 Prediction Result:")
            print(f"   Direction: {action.upper()} {'📈' if action == 'buy' else '📉'}")
            print(f"   Confidence: {confidence:.3f} ({confidence*100:.1f}%)")
            
            # Dapatkan market info terkini
            tick = mt5.symbol_info_tick("XAUUSD")
            if tick:
                spread = (tick.ask - tick.bid) / mt5.symbol_info("XAUUSD").point
                print(f"\n💰 Current Market:")
                print(f"   Bid: {tick.bid:.2f}")
                print(f"   Ask: {tick.ask:.2f}")
                print(f"   Spread: {spread:.0f} points")
            
            # Apply all filters
            if self.should_trade(prediction, confidence, df):
                self.execute_order(action)
            else:
                print(f"\n❌ No trade - filters not passed")
                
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
        print(f"   Lot Size: {self.lot_size}")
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
                
                print(f"\n⏳ Waiting {interval_minutes} minutes...")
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
    import argparse
    
    parser = argparse.ArgumentParser(description='AI Gold Sniper - Version 6.0')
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