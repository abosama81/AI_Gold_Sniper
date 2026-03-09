import MetaTrader5 as mt5

if not mt5.initialize():
    print("Failed to initialize")
else:
    account = mt5.account_info()
    if account is not None:
        print(f"Connected to: {account.server}")
        print(f"Balance: {account.balance}")
        
        symbol = "XAUUSD"
        lot = 0.01
        point = mt5.symbol_info(symbol).point
        price = mt5.symbol_info_tick(symbol).ask
        
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": lot,
            "type": mt5.ORDER_TYPE_BUY,
            "price": price,
            "sl": price - 250 * point,
            "tp": price + 500 * point,
            "deviation": 10,
            "magic": 202403,
            "comment": "Test from Python",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        
        result = mt5.order_send(request)
        
        if result.retcode == mt5.TRADE_RETCODE_DONE:
            print(f"✅ SUCCESS! Ticket: {result.order}")
        else:
            print(f"❌ Failed: {result.retcode}")
    else:
        print("Not logged in")
    
    mt5.shutdown()