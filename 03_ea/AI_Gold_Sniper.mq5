//+------------------------------------------------------------------+
//|                                                   AI_Gold_Sniper |
//|                                              Version 1.0 - Base |
//+------------------------------------------------------------------+
#property copyright "AI Gold Sniper"
#property version   "1.00"
#property strict

// Input parameters
input double LotSize = 0.01;           // Fixed lot size
input int StopLossPoints = 50;          // Stop Loss in points
input int TakeProfitPoints = 100;       // Take Profit in points
input int MagicNumber = 202403;         // EA Magic Number
input int Slippage = 10;                // Slippage in points
input string CommandsFile = "04_communication\\commands.json"; // Signal file path

// Global variables
int handle_file;
string processed_signals[];

//+------------------------------------------------------------------+
//| Expert initialization function                                   |
//+------------------------------------------------------------------+
int OnInit()
{
   Print("AI Gold Sniper EA initialized");
   Print("Looking for signals in: ", CommandsFile);
   return(INIT_SUCCEEDED);
}

//+------------------------------------------------------------------+
//| Expert tick function                                             |
//+------------------------------------------------------------------+
void OnTick()
{
   // Check for signals every 5 seconds (to avoid overloading)
   static datetime last_check = 0;
   if(TimeCurrent() - last_check < 5)
      return;
      
   last_check = TimeCurrent();
   
   // Read signal from file
   string signal = ReadSignalFromFile();
   
   if(signal != "")
   {
      ProcessSignal(signal);
   }
}

//+------------------------------------------------------------------+
//| Read signal from JSON file                                       |
//+------------------------------------------------------------------+
string ReadSignalFromFile()
{
   string signal = "";
   
   // Check if file exists
   if(!FileIsExist(CommandsFile))
      return "";
      
   // Open file for reading
   handle_file = FileOpen(CommandsFile, FILE_READ|FILE_TXT|FILE_COMMON);
   if(handle_file == INVALID_HANDLE)
   {
      Print("Failed to open signal file");
      return "";
   }
   
   // Read file content
   string content = "";
   while(!FileIsEnding(handle_file))
   {
      content += FileReadString(handle_file) + " ";
   }
   FileClose(handle_file);
   
   // Simple parsing (for demo, better to use JSON parser in production)
   if(StringFind(content, "buy") > 0)
      signal = "buy";
   else if(StringFind(content, "sell") > 0)
      signal = "sell";
   else if(StringFind(content, "close") > 0)
      signal = "close";
   
   // Delete file after reading
   FileDelete(CommandsFile);
   
   return signal;
}

//+------------------------------------------------------------------+
//| Process signal and execute trade                                 |
//+------------------------------------------------------------------+
void ProcessSignal(string signal)
{
   Print("Signal received: ", signal);
   
   if(signal == "buy")
      OpenBuy();
   else if(signal == "sell")
      OpenSell();
   else if(signal == "close")
      CloseAllPositions();
}

//+------------------------------------------------------------------+
//| Open Buy position                                                |
//+------------------------------------------------------------------+
void OpenBuy()
{
   MqlTradeRequest request = {};
   MqlTradeResult result = {};
   
   double price = SymbolInfoDouble(_Symbol, SYMBOL_ASK);
   double sl = price - StopLossPoints * _Point;
   double tp = price + TakeProfitPoints * _Point;
   
   request.action = TRADE_ACTION_DEAL;
   request.symbol = _Symbol;
   request.volume = LotSize;
   request.type = ORDER_TYPE_BUY;
   request.price = price;
   request.sl = sl;
   request.tp = tp;
   request.deviation = Slippage;
   request.magic = MagicNumber;
   request.comment = "AI Gold Sniper Buy";
   
   if(OrderSend(request, result))
   {
      Print("Buy order placed. Ticket: ", result.order);
   }
   else
   {
      Print("Buy order failed. Error: ", result.retcode);
   }
}

//+------------------------------------------------------------------+
//| Open Sell position                                               |
//+------------------------------------------------------------------+
void OpenSell()
{
   MqlTradeRequest request = {};
   MqlTradeResult result = {};
   
   double price = SymbolInfoDouble(_Symbol, SYMBOL_BID);
   double sl = price + StopLossPoints * _Point;
   double tp = price - TakeProfitPoints * _Point;
   
   request.action = TRADE_ACTION_DEAL;
   request.symbol = _Symbol;
   request.volume = LotSize;
   request.type = ORDER_TYPE_SELL;
   request.price = price;
   request.sl = sl;
   request.tp = tp;
   request.deviation = Slippage;
   request.magic = MagicNumber;
   request.comment = "AI Gold Sniper Sell";
   
   if(OrderSend(request, result))
   {
      Print("Sell order placed. Ticket: ", result.order);
   }
   else
   {
      Print("Sell order failed. Error: ", result.retcode);
   }
}

//+------------------------------------------------------------------+
//| Close all positions                                              |
//+------------------------------------------------------------------+
void CloseAllPositions()
{
   for(int i = PositionsTotal() - 1; i >= 0; i--)
   {
      if(PositionSelectByTicket(PositionGetTicket(i)))
      {
         if(PositionGetString(POSITION_SYMBOL) == _Symbol)
         {
            // Close logic here
            Print("Closing position: ", PositionGetTicket(i));
         }
      }
   }
}

//+------------------------------------------------------------------+
//| Expert deinitialization function                                 |
//+------------------------------------------------------------------+
void OnDeinit(const int reason)
{
   Print("AI Gold Sniper EA deinitialized");
}