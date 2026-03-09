"""
AI GOLD SNIPER - REAL TIME PREDICTOR
Version: 7.2 (Dengan Dual Filter: Market Hours + Volatility)
Parameter:
- confidence_threshold = 0.58
- max_spread = 40 (4 pips)
- sl_points = 250
- tp_points = 500
- base_lot = 0.01
- max_daily_trades = 40
"""

import pandas as pd
import numpy as np
import MetaTrader5 as mt5
import joblib
import time
import os
from datetime import datetime, timedelta
import pytz
import warnings
warnings.filterwarnings('ignore')

# Import modul kita
from feature_engineering import create_features_for_ml

class AIGoldSniper:
    """
    Main class untuk AI Gold Sniper - Versi Auto-Adjust Lot Size
    """
    
    def __init__(self, 
                 model_path='01_data/models/xgboost_gold_model.pkl',
                 features_path='01_data/models/feature_list.pkl'):
        """
        Inisialisasi AI Gold Sniper dengan parameter optimum
        """
        print("\n" + "="*60)
        print("🤖 AI GOLD SNIPER - VERSION 7.2 (Dual Filter)")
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
        
        # Dapatkan balance semasa
        account_info = mt5.account_info()
        if account_info:
            self.balance = account_info.balance
            print(f"✅ MT5 connected - Balance: ${self.balance:.2f}")
        else:
            self.balance = 1000
            print(f"✅ MT5 connected - Balance unknown, using default $1000")
        
        print(f"   Current Spread: {symbol_info.spread} points")
        print(f"   Digits: {symbol_info.digits}")
        
        # ===== PARAMETER UTAMA =====
        self.confidence_threshold = 0.58      # Signal berkualiti tinggi
        self.min_time_between_signals = 300   # 5 minit antara signal
        self.last_signal_time = None
        self.max_daily_trades = 100            # 100 trades sehari
        self.trades_today = 0
        self.current_date = datetime.now().date()
        
        # SAFETY PARAMETERS
        self.max_daily_loss = 100               # Stop kalau loss $100 (10% modal $1000)
        self.max_consecutive_loss = 5           # Stop kalau loss 5 berturut-turut
        self.daily_loss = 0                      # Tracking loss hari ini
        self.consecutive_loss = 0                # Tracking loss berturut-turut
        self.consecutive_win = 0                  # Tracking win berturut-turut
        
        # GOLD SPESIFIC PARAMETERS
        self.max_spread = 40                     # 40 points = 4 pips
        self.base_lot = 0.01                     # Base lot untuk rujukan
        self.lot_size = self.base_lot             # Lot size semasa (akan diadjust)
        self.min_lot = 0.01                       # Minimum lot
        self.max_lot = 0.1                        # Maximum lot
        self.max_risk_per_trade = 0.02            # Max 2% risk per trade
        self.sl_points = 250                      # SL 250 points (25 pips)
        self.tp_points = 500                      # TP 500 points (50 pips)
        self.min_atr_ratio = 0.5
        self.min_volatility = 15                  # Minimum ATR untuk trade (15 points)
        
        # Session times (GMT)
        self.sessions = {
            'london': (8, 17),
            'new_york': (13, 22),
            'asia': (0, 8)
        }
        # ===========================================
        
        print(f"\n⚙️  LIVE TRADING PARAMETERS:")
        print(f"   Confidence Threshold: {self.confidence_threshold}")
        print(f"   Max Spread: {self.max_spread} points (4 pips)")
        print(f"   Stop Loss: {self.sl_points} points")
        print(f"   Take Profit: {self.tp_points} points")
        print(f"   Risk/Reward: 1:{self.tp_points/self.sl_points:.1f}")
        print(f"   Base Lot: {self.base_lot}")
        print(f"   Lot Size: {self.lot_size} (auto-adjust)")
        print(f"   Max Daily Trades: {self.max_daily_trades}")
        print(f"   Max Daily Loss: ${self.max_daily_loss}")
        print(f"   Max Consecutive Loss: {self.max_consecutive_loss}")
        print(f"   Min Volatility: {self.min_volatility} points")
        
        print("\n" + "="*60)
        print("✅ AI GOLD SNIPER - READY FOR LIVE TRADING")
        print("="*60 + "\n")
    
    # ==================== AUTO-ADJUST LOT SIZE FUNCTIONS ====================
    
    def get_recent_win_rate(self, n_trades=20):
        """
        Kira win rate untuk last N trades
        """
        closed_file = "05_tests/logs/closed_positions.csv"
        
        if not os.path.exists(closed_file):
            return 0.5  # Default 50% kalau belum ada data
        
        try:
            df = pd.read_csv(closed_file)
            recent = df.tail(n_trades)
            if len(recent) == 0:
                return 0.5
            
            wins = len(recent[recent['profit'] > 0])
            return wins / len(recent)
        except:
            return 0.5

    def get_win_loss_streak(self):
        """
        Check current win/loss streak
        """
        closed_file = "05_tests/logs/closed_positions.csv"
        
        if not os.path.exists(closed_file):
            return {'type': 'none', 'count': 0}
        
        try:
            df = pd.read_csv(closed_file)
            if len(df) == 0:
                return {'type': 'none', 'count': 0}
            
            recent = df.tail(10)  # Check last 10 trades
            streak_type = None
            streak_count = 0
            
            for _, row in recent.iterrows():
                if row['profit'] > 0:
                    if streak_type == 'loss':
                        break
                    streak_type = 'win'
                    streak_count += 1
                else:
                    if streak_type == 'win':
                        break
                    streak_type = 'loss'
                    streak_count += 1
            
            return {'type': streak_type, 'count': streak_count}
        except:
            return {'type': 'none', 'count': 0}

    def calculate_adaptive_lot(self):
        """
        Kira lot size berdasarkan multiple factors
        """
        # Base lot dari setting
        base_lot = self.base_lot
        
        # Factor 1: Balance (50% influence)
        balance_factor = self.balance / 1000  # Normalized to $1,000
        balance_factor = min(max(balance_factor, 0.5), 2.0)  # Cap 0.5x - 2x
        
        # Factor 2: Win rate (30% influence) - Kelly Criterion
        win_rate = self.get_recent_win_rate(20)
        if win_rate > 0.5:
            kelly = (win_rate * 2 - (1 - win_rate)) / 2
            kelly = max(0, min(kelly, 0.25))  # Cap at 25% increase
        else:
            kelly = -0.1  # Kurangkan 10% kalau win rate rendah
        
        # Factor 3: Streak (20% influence)
        streak = self.get_win_loss_streak()
        streak_factor = 1.0
        
        if streak['type'] == 'loss':
            if streak['count'] >= 3:
                streak_factor = 0.5  # Cut half
            elif streak['count'] >= 2:
                streak_factor = 0.7  # Kurang 30%
        elif streak['type'] == 'win':
            if streak['count'] >= 3:
                streak_factor = 1.2  # Tambah 20%
            elif streak['count'] >= 2:
                streak_factor = 1.1  # Tambah 10%
        
        # Combine all factors
        adjusted_lot = base_lot * balance_factor * (1 + kelly) * streak_factor
        
        # Round to 2 decimal places
        adjusted_lot = round(adjusted_lot, 2)
        
        # Safety 1: Lot terhad antara min_lot - max_lot
        adjusted_lot = min(max(adjusted_lot, self.min_lot), self.max_lot)
        
        # Safety 2: Risk tak boleh > max_risk_per_trade (2%)
        risk_amount = adjusted_lot * self.sl_points * 0.1
        max_risk = self.balance * self.max_risk_per_trade
        
        if risk_amount > max_risk:
            adjusted_lot = max_risk / (self.sl_points * 0.1)
            adjusted_lot = round(adjusted_lot, 2)
            adjusted_lot = min(max(adjusted_lot, self.min_lot), self.max_lot)
        
        return adjusted_lot

    def log_lot_adjustment(self, old_lot, new_lot, reason):
        """
        Log bila lot size berubah
        """
        log_file = "05_tests/logs/lot_adjustments.csv"
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        
        streak = self.get_win_loss_streak()
        win_rate = self.get_recent_win_rate(20)
        
        data = {
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'old_lot': old_lot,
            'new_lot': new_lot,
            'reason': reason,
            'balance': self.balance,
            'win_rate': win_rate,
            'streak': f"{streak['type']}_{streak['count']}"
        }
        
        df = pd.DataFrame([data])
        if os.path.exists(log_file):
            df.to_csv(log_file, mode='a', header=False, index=False)
        else:
            df.to_csv(log_file, index=False)
        
        print(f"📊 Lot adjusted: {old_lot} → {new_lot} ({reason})")
    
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
    
    def is_asia_session(self):
        """Cek sesi Asia"""
        try:
            gmt = pytz.timezone('GMT')
            current_time = datetime.now(gmt)
            current_hour = current_time.hour
            start, end = self.sessions['asia']
            return start <= current_hour <= end
        except:
            return False
    
    def check_market_hours(self):
        """Cek jam pasar optimal"""
        is_london = self.is_london_session()
        is_ny = self.is_new_york_session()
        is_asia = self.is_asia_session()
        
        if is_london and is_ny:
            print("   🔥 Overlap Session: London + New York (MOST ACTIVE!)")
            return True
        elif is_london:
            print("   🇬🇧 London Session")
            return True
        elif is_ny:
            print("   🇺🇸 New York Session")
            return True
        elif is_asia:
            print("   🌏 Asian Session - Pergerakan terhad")
            return True  # Asia dibenarkan, tapi akan disaring oleh volatility check
        else:
            print("   🌙 After Hours - Sangat sepi")
            return False
    
    # ===== FUNGSI BARU: VOLATILITY CHECK =====
    def check_volatility_for_trade(self, df):
        """
        Guna ATR untuk decide sama ada market cukup bergerak
        """
        try:
            if 'atr_14' not in df.columns:
                print("   ⚠️ ATR not available, assuming volatility OK")
                return True
            
            current_atr = df['atr_14'].iloc[-1]
            
            print(f"   📊 Current ATR: {current_atr:.2f} points")
            print(f"   📊 Min Required: {self.min_volatility} points")
            
            # Kalau ATR > min_volatility, means ada pergerakan yang cukup
            if current_atr < self.min_volatility:
                print(f"   ❌ Volatility terlalu rendah: {current_atr:.2f} < {self.min_volatility}")
                return False
            
            print(f"   ✅ Volatility mencukupi: {current_atr:.2f}")
            return True
        except Exception as e:
            print(f"   ⚠️ Error checking volatility: {e}")
            return True  # Default to True kalau error
    
    def check_volatility(self, df):
        """Cek kecukupan volatiliti untuk filter asal (guna min_atr_ratio)"""
        try:
            if 'atr_14' not in df.columns:
                return True
            
            current_atr = df['atr_14'].iloc[-1]
            avg_atr = df['atr_14'].iloc[-20:].mean()
            min_atr = avg_atr * self.min_atr_ratio
            
            print(f"   📊 Current ATR: {current_atr:.2f}")
            print(f"   📊 Min Required (ratio): {min_atr:.2f}")
            
            if current_atr < min_atr:
                print(f"   ❌ Volatiliti terlalu rendah (ratio)")
                return False
            
            print(f"   ✅ Volatiliti OK (ratio)")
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
            self.consecutive_win = 0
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
    
    # ===== INI BAHAGIAN YANG DIUBAH - SHOULD TRADE DENGAN KEDUA-DUA FILTER =====
    def should_trade(self, prediction, confidence, df):
        """
        Semua filter Gold dan safety - DENGAN KEDUA-DUA FILTER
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
        
        # 2. Market Hours Check
        print(f"\n2. Market Hours Check:")
        market_hours_ok = self.check_market_hours()
        
        # 3. Volatility Check (UNTUK TRADE)
        print(f"\n3. Volatility Check (for trading):")
        volatility_ok = self.check_volatility_for_trade(df)
        
        # 4. Traditional Volatility Check (guna ratio) - optional
        print(f"\n4. Traditional Volatility Check (ratio):")
        traditional_vol_ok = self.check_volatility(df)
        
        # 5. Spread Check
        print(f"\n5. Spread Check:")
        if not self.check_spread():
            return False
        
        # 6. News Time Check
        print(f"\n6. News Time Check:")
        if not self.check_news_time():
            return False
        
        # 7. Daily Limits Check
        print(f"\n7. Daily Limits Check:")
        if not self.check_daily_limit():
            return False
        
        # ===== KEPUTUSAN: TRADE ATAU TIDAK =====
        # Trade jika:
        # - Market hours OK (London/NY/Overlap) ATAU
        # - Volatility OK (ATR > min_volatility) DAN traditional volatility OK
        
        print(f"\n📊 FINAL DECISION:")
        print(f"   Market Hours OK: {market_hours_ok}")
        print(f"   Volatility OK: {volatility_ok}")
        print(f"   Traditional Vol OK: {traditional_vol_ok}")
        
        if market_hours_ok:
            print("   ✅ TRADE ALLOWED: Market hours OK")
            print("\n" + "="*60)
            print("✅ ALL CHECKS PASSED! READY TO TRADE")
            print("="*60)
            return True
        elif volatility_ok and traditional_vol_ok:
            print("   ✅ TRADE ALLOWED: Volatility OK (non-market hours)")
            print("\n" + "="*60)
            print("✅ ALL CHECKS PASSED! READY TO TRADE")
            print("="*60)
            return True
        else:
            print("   ❌ TRADE REJECTED: Neither market hours nor volatility sufficient")
            return False
    
    # ==================== ORDER EXECUTION ====================
    
    def execute_order(self, action):
        """
        Execute order terus ke MT5 tanpa file
        """
        symbol = "XAUUSD"
        
        # Kira adaptive lot size sebelum execute
        old_lot = self.lot_size
        new_lot = self.calculate_adaptive_lot()
        
        if new_lot != old_lot:
            self.log_lot_adjustment(old_lot, new_lot, "Auto-adjust")
            self.lot_size = new_lot
        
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
        print(f"   Lot Size: {lot}")
        print(f"   Price: {price:.2f}")
        print(f"   SL: {sl:.2f} ({self.sl_points} points)")
        print(f"   TP: {tp:.2f} ({self.tp_points} points)")
        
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
            'lot_size': self.lot_size,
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
    
    # ================ TRACKING POSITION FUNCTIONS ================
    
    def monitor_positions(self):
        """
        Monitor semua position terbuka dan rekod bila closed
        """
        try:
            positions = mt5.positions_get(symbol="XAUUSD")
            
            if positions is None:
                return
            
            for pos in positions:
                if pos.magic == 202403:
                    ticket = pos.ticket
                    
                    if not self.is_position_tracked(ticket):
                        self.track_position(ticket, pos)
            
            self.check_closed_positions()
            
        except Exception as e:
            print(f"Error monitoring positions: {e}")

    def is_position_tracked(self, ticket):
        """Check sama ada ticket dah direkod"""
        tracking_file = "05_tests/logs/positions_tracking.csv"
        
        if not os.path.exists(tracking_file):
            return False
        
        try:
            df = pd.read_csv(tracking_file)
            return ticket in df['ticket'].values
        except:
            return False

    def track_position(self, ticket, pos):
        """Rekod position baru"""
        tracking_file = "05_tests/logs/positions_tracking.csv"
        os.makedirs(os.path.dirname(tracking_file), exist_ok=True)
        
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
        
        if os.path.exists(tracking_file):
            df.to_csv(tracking_file, mode='a', header=False, index=False)
        else:
            df.to_csv(tracking_file, index=False)
        
        print(f"📝 Position {ticket} tracked")

    def check_closed_positions(self):
        """Check closed positions dan rekod profit/loss"""
        tracking_file = "05_tests/logs/positions_tracking.csv"
        closed_log_file = "05_tests/logs/closed_positions.csv"
        
        if not os.path.exists(tracking_file):
            return
        
        df_tracking = pd.read_csv(tracking_file)
        open_positions = df_tracking[df_tracking['status'] == 'open']
        
        for _, row in open_positions.iterrows():
            ticket = row['ticket']
            
            history = mt5.history_deals_get(
                datetime.now() - timedelta(days=7),
                datetime.now()
            )
            
            if history:
                for deal in history:
                    if deal.order == ticket:
                        profit = deal.profit
                        
                        df_tracking.loc[df_tracking['ticket'] == ticket, 'status'] = 'closed'
                        df_tracking.loc[df_tracking['ticket'] == ticket, 'exit_time'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                        df_tracking.loc[df_tracking['ticket'] == ticket, 'exit_price'] = deal.price
                        df_tracking.loc[df_tracking['ticket'] == ticket, 'profit'] = profit
                        
                        df_tracking.to_csv(tracking_file, index=False)
                        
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
                        
                        if profit < 0:
                            self.daily_loss += abs(profit)
                            self.consecutive_loss += 1
                            self.consecutive_win = 0
                            print(f"❌ Position {ticket} CLOSED with LOSS: ${profit:.2f}")
                        else:
                            self.consecutive_loss = 0
                            self.consecutive_win += 1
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
            # Update balance
            account_info = mt5.account_info()
            if account_info:
                self.balance = account_info.balance
            
            # Update date untuk reset harian
            today = datetime.now().date()
            if today != self.current_date:
                self.trades_today = 0
                self.daily_loss = 0
                self.consecutive_loss = 0
                self.consecutive_win = 0
                self.current_date = today
                print("📅 New day - limits reset")
            
            # Monitor positions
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
        print(f"   Max Spread: {self.max_spread} points (4 pips)")
        print(f"   SL/TP: {self.sl_points}/{self.tp_points}")
        print(f"   Base Lot: {self.base_lot}")
        print(f"   Lot Size: {self.lot_size} (auto-adjust)")
        print(f"   Max Daily Trades: {self.max_daily_trades}")
        print(f"   Max Daily Loss: ${self.max_daily_loss}")
        print(f"   Max Consecutive Loss: {self.max_consecutive_loss}")
        print(f"   Min Volatility: {self.min_volatility} points")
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
    
    parser = argparse.ArgumentParser(description='AI Gold Sniper - Version 7.2')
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