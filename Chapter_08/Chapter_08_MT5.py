import warnings
from datetime import datetime
import pandas as pd
import MetaTrader5 as mt5
warnings.filterwarnings("ignore")
mt5.initialize()


class MT5:

   def get_data(symbol, n, timeframe=mt5.TIMEFRAME_D1):
        """ Функция для импорта данных выбранного символа"""

        # Инициализируем соединение если его нет
        mt5.initialize()

        # Получаем текущую дату
        utc_from = datetime.now()

        # Импортируем данные в кортеж
        rates = mt5.copy_rates_from(symbol, timeframe, utc_from, n)

        # Преобразуем кортеж в dataframe
        rates_frame = pd.DataFrame(rates)

        # Конвертируем время в секундах в формат datetime
        rates_frame['time'] = pd.to_datetime(rates_frame['time'], unit='s')

        # Конвертируем колонку "time" в правильный формат
        rates_frame['time'] = pd.to_datetime(rates_frame['time'], format='%Y-%m-%d')

        # Устанавливаем колонку time как индекс dataframe
        rates_frame = rates_frame.set_index('time')
        return rates_frame

   def orders(symbol, lot, buy=True, id_position=None):
       """ Отправка ордеров """

       # Инициализируем соединение если его нет
       if mt5.initialize() == False:
           mt5.initialize()

       # Получаем режим заполнения 
       filling_mode = mt5.symbol_info(symbol).filling_mode - 1

       # Получаем цену ask
       ask_price = mt5.symbol_info_tick(symbol).ask

       # Получаем цену bid
       bid_price = mt5.symbol_info_tick(symbol).bid

       # Получаем пункт актива
       point = mt5.symbol_info(symbol).point

       deviation = 20  # mt5.getSlippage(symbol)
       # **************************** Открываем сделку *****************************
       if id_position == None:

           # Параметры ордера на покупку
           if buy:
               type_trade = mt5.ORDER_TYPE_BUY
               sl = ask_price*(1-0.01)
               tp = ask_price*(1+0.01)
               price = ask_price

           # Параметры ордера на продажу
           else:
               type_trade = mt5.ORDER_TYPE_SELL
               sl = bid_price*(1+0.01)
               tp = bid_price*(1-0.01)
               price = bid_price

           # Открываем сделку
           request = {
               "action": mt5.TRADE_ACTION_DEAL,
               "symbol": symbol,
               "volume": lot,
               "type": type_trade,
               "price": price,
               "deviation": deviation,
               "sl": sl,
               "tp": tp,
               "magic": 234000,
               "comment": "ордер python скрипта",
               "type_time": mt5.ORDER_TIME_GTC,
               "type_filling": filling_mode,
           }
           # отправляем торговый запрос
           result = mt5.order_send(request)
           result_comment = result.comment

       # **************************** Закрываем сделку *****************************
       else:
           # Параметры ордера на покупку
           if buy:
               type_trade = mt5.ORDER_TYPE_SELL
               price = bid_price

           # Параметры ордера на продажу
           else:
               type_trade = mt5.ORDER_TYPE_BUY
               price = ask_price

           # Закрываем сделку
           request = {
               "action": mt5.TRADE_ACTION_DEAL,
               "symbol": symbol,
               "volume": lot,
               "type": type_trade,
               "position": id_position,
               "price": price,
               "deviation": deviation,
               "magic": 234000,
               "comment": "ордер python скрипта",
               "type_time": mt5.ORDER_TIME_GTC,
               "type_filling": filling_mode,
           }

           # отправляем торговый запрос
           result = mt5.order_send(request)
           result_comment = result.comment
       return result.comment

   def resume():
      """ Возвращает текущие позиции. Position=0 --> Покупка """
      # Инициализируем соединение если его нет
      mt5.initialize()

      # Определяем имена колонок, которые создадим
      colonnes = ["ticket", "position", "symbol", "volume"]

      # Получаем текущие открытые сделки
      current = mt5.positions_get()

      # Создаем пустой dataframe
      summary = pd.DataFrame()

      # Цикл для добавления каждой строки в dataframe
      # (Можно улучшить используя список списков)
      for element in current:
           element_pandas = pd.DataFrame([element.ticket,
                                          element.type,
                                          element.symbol,
                                          element.volume],
                                         index=colonnes).transpose()
           summary = pd.concat((summary, element_pandas), axis=0)

      return summary


   def run(symbol, long, short, lot):

        # Инициализируем соединение если его нет
        if mt5.initialize() == False:
            mt5.initialize()

        # Выбираем символ
        print("------------------------------------------------------------------")
        print("Дата: ", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        print("СИМВОЛ:", symbol)

        # Инициализируем устройство
        current_open_positions = MT5.resume()
        # Покупка или продажа
        print(f"ПОКУПКА: {long} \t  ПРОДАЖА: {short}")

        """ Закрываем сделку при необходимости """
        # Определяем тип сделки
        try:
            position = current_open_positions.loc[current_open_positions["symbol"]==symbol].values[0][1]

            identifier = current_open_positions.loc[current_open_positions["symbol"]==symbol].values[0][0]
        except:
            position= None
            identifier = None

        print(f"ПОЗИЦИЯ: {position} \t ID: {identifier}")

        # Закрываем сделки
        if long==True and position==0:
            long=False

        elif long==False and position==0:
            res = MT5.orders(symbol, lot, buy=True, id_position=identifier)
            print(f"ЗАКРЫТИЕ ЛОНГ ПОЗИЦИИ: {res}")

        elif short==True and position ==1:
            short=False

        elif short == False and position == 1:
            res = MT5.orders(symbol, lot, buy=False, id_position=identifier)
            print(f"ЗАКРЫТИЕ КОРОТКОЙ ПОЗИЦИИ: {res}")

        else:
            pass


        """ Покупка или продажа """
        if long==True:

            res = MT5.orders(symbol, lot, buy=True, id_position=None)
            print(f"ОТКРЫТИЕ ЛОНГ ПОЗИЦИИ: {res}")

        if short==True:
            res = MT5.orders(symbol, lot, buy=False, id_position=None)
            print(f"ОТКРЫТИЕ КОРОТКОЙ ПОЗИЦИИ: {res}")

        print("------------------------------------------------------------------")

   def close_all_night():
        """Закрываем все позиции на ночь"""
        result = MT5.resume()
        for i in range(len(result)):
            before =  mt5.account_info().balance
            row = result.iloc[0+i:1+i,:]
            if row["position"][0]==0:
                res = MT5.orders(row["symbol"][0], row["volume"][0], buy=True, id_position=row["ticket"][0])

            else:
                res = MT5.orders(row["symbol"][0], row["volume"][0], buy=False, id_position=row["ticket"][0])