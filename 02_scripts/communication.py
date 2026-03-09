import json
import os
import time
from datetime import datetime

COMMANDS_FILE = "04_communication/commands.json"
LOG_FILE = "04_communication/log.txt"

def write_signal(action, symbol="XAUUSD", lot_size=0.01, sl_points=50, tp_points=100):
    """
    Tulis sinyal trading ke file JSON
    
    Parameters:
    action: "buy", "sell", atau "close"
    """
    signal = {
        "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "action": action,
        "symbol": symbol,
        "lot_size": lot_size,
        "stop_loss_points": sl_points,
        "take_profit_points": tp_points,
        "signal_id": f"sig_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    }
    
    # Tulis ke file
    with open(COMMANDS_FILE, 'w') as f:
        json.dump(signal, f, indent=2)
    
    # Log
    with open(LOG_FILE, 'a') as f:
        f.write(f"[{datetime.now()}] Sinyal ditulis: {action}\n")
    
    print(f"Sinyal {action} ditulis ke file")
    return signal["signal_id"]

def read_signal():
    """
    Baca sinyal dari file JSON
    """
    if not os.path.exists(COMMANDS_FILE):
        return None
    
    try:
        with open(COMMANDS_FILE, 'r') as f:
            signal = json.load(f)
        return signal
    except:
        return None

def clear_signal():
    """
    Hapus file sinyal setelah dieksekusi
    """
    if os.path.exists(COMMANDS_FILE):
        os.remove(COMMANDS_FILE)
        print("File sinyal dihapus")

# Test
if __name__ == "__main__":
    # Test tulis sinyal
    write_signal("buy")
    time.sleep(1)
    
    # Test baca sinyal
    sig = read_signal()
    print(f"Sinyal terbaca: {sig}")
    
    # Test hapus
    clear_signal()