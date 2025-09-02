# Глава 8: MetaTrader 5 - Реальная торговля

## 📝 Описание
Практическая реализация алгоритмических торговых стратегий через подключение к MetaTrader 5. Изучение автоматизации торговых решений и исполнения ордеров в реальном времени.

## 🎯 Цель
Научиться интегрировать торговые стратегии с реальной торговой платформой MT5, автоматизировать процесс принятия торговых решений и управления рисками.

## ⚠️ Важные предупреждения
- **Риски реальной торговли**: всегда начинайте с демо-счета
- **Тестирование обязательно**: проверяйте стратегии на исторических данных
- **Управление капиталом**: никогда не рискуйте больше, чем можете позволить себе потерять
- **Технические сбои**: имейте план действий при отказе системы

## 📚 Содержание

### 🔌 Подключение к MetaTrader 5

```python
import MetaTrader5 as mt5
from datetime import datetime
import pandas as pd
import numpy as np

# Инициализация подключения
def initialize_mt5():
    """Инициализация подключения к MT5"""
    if not mt5.initialize():
        print("Ошибка инициализации MT5")
        return False
    
    print("MT5 успешно инициализирован")
    
    # Информация о терминале
    terminal_info = mt5.terminal_info()
    print(f"Терминал: {terminal_info.name}")
    print(f"Компания: {terminal_info.company}")
    print(f"Путь к данным: {terminal_info.data_path}")
    
    return True

# Информация о счете
def get_account_info():
    """Получение информации о торговом счете"""
    account_info = mt5.account_info()
    if account_info is None:
        print("Не удалось получить информацию о счете")
        return None
    
    info_dict = account_info._asdict()
    print("=== ИНФОРМАЦИЯ О СЧЕТЕ ===")
    print(f"Логин: {info_dict['login']}")
    print(f"Сервер: {info_dict['server']}")
    print(f"Баланс: {info_dict['balance']:.2f} {info_dict['currency']}")
    print(f"Эквити: {info_dict['equity']:.2f} {info_dict['currency']}")
    print(f"Маржа: {info_dict['margin']:.2f} {info_dict['currency']}")
    print(f"Свободная маржа: {info_dict['margin_free']:.2f} {info_dict['currency']}")
    
    return info_dict

# Инициализация
initialize_mt5()
account_info = get_account_info()
```

### 📊 Класс MT5 для торговых операций

```python
class MT5TradingClient:
    """Клиент для торговли через MetaTrader 5"""
    
    def __init__(self):
        self.initialized = self.initialize()
    
    def initialize(self):
        """Инициализация MT5"""
        if not mt5.initialize():
            print("Ошибка инициализации MT5")
            return False
        return True
    
    def get_data(self, symbol, n, timeframe=mt5.TIMEFRAME_D1):
        """Получение исторических данных"""
        if not self.initialized:
            return None
        
        # Получение данных
        utc_from = datetime.now()
        rates = mt5.copy_rates_from(symbol, timeframe, utc_from, n)
        
        if rates is None:
            print(f"Не удалось получить данные для {symbol}")
            return None
        
        # Преобразование в DataFrame
        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        df = df.set_index('time')
        
        # Переименование колонок
        df.columns = ['Open', 'High', 'Low', 'Close', 'Volume', 'Spread', 'Real_Volume']
        
        return df
    
    def get_symbol_info(self, symbol):
        """Получение информации о символе"""
        symbol_info = mt5.symbol_info(symbol)
        if symbol_info is None:
            print(f"Символ {symbol} не найден")
            return None
        
        info_dict = symbol_info._asdict()
        print(f"=== ИНФОРМАЦИЯ О {symbol} ===")
        print(f"Точность: {info_dict['digits']} знаков")
        print(f"Размер пункта: {info_dict['point']}")
        print(f"Размер контракта: {info_dict['volume_min']} - {info_dict['volume_max']}")
        print(f"Шаг изменения лота: {info_dict['volume_step']}")
        print(f"Спред: {info_dict['spread']} пунктов")
        
        return info_dict
    
    def get_current_price(self, symbol):
        """Получение текущей цены"""
        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            return None
        
        return {
            'bid': tick.bid,
            'ask': tick.ask,
            'spread': tick.ask - tick.bid,
            'time': datetime.fromtimestamp(tick.time)
        }
    
    def place_order(self, symbol, order_type, volume, price=None, sl=None, tp=None, comment="Python order"):
        """Размещение ордера"""
        
        # Получение информации о символе
        symbol_info = mt5.symbol_info(symbol)
        if symbol_info is None:
            print(f"Символ {symbol} не найден")
            return None
        
        # Получение текущих цен
        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            print(f"Не удалось получить цены для {symbol}")
            return None
        
        # Определение цены исполнения
        if order_type == mt5.ORDER_TYPE_BUY:
            price = tick.ask if price is None else price
        elif order_type == mt5.ORDER_TYPE_SELL:
            price = tick.bid if price is None else price
        
        # Формирование запроса
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": volume,
            "type": order_type,
            "price": price,
            "sl": sl,
            "tp": tp,
            "deviation": 20,
            "magic": 234000,
            "comment": comment,
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        
        # Отправка ордера
        result = mt5.order_send(request)
        
        if result.retcode != mt5.TRADE_RETCODE_DONE:
            print(f"Ошибка размещения ордера: {result.retcode}")
            print(f"Комментарий: {result.comment}")
            return None
        
        print(f"Ордер успешно размещен: {result.order}")
        return result
    
    def get_positions(self, symbol=None):
        """Получение открытых позиций"""
        if symbol is None:
            positions = mt5.positions_get()
        else:
            positions = mt5.positions_get(symbol=symbol)
        
        if positions is None:
            return pd.DataFrame()
        
        # Преобразование в DataFrame
        df = pd.DataFrame([position._asdict() for position in positions])
        
        return df
    
    def close_position(self, position_ticket):
        """Закрытие позиции по тикету"""
        positions = mt5.positions_get(ticket=position_ticket)
        if not positions:
            print(f"Позиция {position_ticket} не найдена")
            return None
        
        position = positions[0]
        symbol = position.symbol
        volume = position.volume
        
        # Определение типа закрывающего ордера
        if position.type == mt5.POSITION_TYPE_BUY:
            order_type = mt5.ORDER_TYPE_SELL
            price = mt5.symbol_info_tick(symbol).bid
        else:
            order_type = mt5.ORDER_TYPE_BUY
            price = mt5.symbol_info_tick(symbol).ask
        
        # Формирование запроса на закрытие
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": volume,
            "type": order_type,
            "position": position_ticket,
            "price": price,
            "deviation": 20,
            "magic": 234000,
            "comment": "Close position",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        
        result = mt5.order_send(request)
        
        if result.retcode != mt5.TRADE_RETCODE_DONE:
            print(f"Ошибка закрытия позиции: {result.retcode}")
            return None
        
        print(f"Позиция {position_ticket} успешно закрыта")
        return result
    
    def close_all_positions(self):
        """Закрытие всех открытых позиций"""
        positions = self.get_positions()
        
        if positions.empty:
            print("Открытых позиций нет")
            return
        
        closed_count = 0
        for _, position in positions.iterrows():
            result = self.close_position(position['ticket'])
            if result is not None:
                closed_count += 1
        
        print(f"Закрыто позиций: {closed_count} из {len(positions)}")

# Создание экземпляра клиента
mt5_client = MT5TradingClient()
```

### 🤖 Автоматизированная торговая стратегия

```python
import time
import threading
from datetime import datetime, timedelta

class AutomatedTradingStrategy:
    """Автоматизированная торговая стратегия"""
    
    def __init__(self, mt5_client, symbol, lot_size=0.1):
        self.client = mt5_client
        self.symbol = symbol
        self.lot_size = lot_size
        self.running = False
        self.positions = {}
        
    def calculate_indicators(self, data):
        """Расчет технических индикаторов"""
        # Простые скользящие средние
        data['SMA_20'] = data['Close'].rolling(20).mean()
        data['SMA_50'] = data['Close'].rolling(50).mean()
        
        # RSI
        delta = data['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        data['RSI'] = 100 - (100 / (1 + rs))
        
        return data
    
    def generate_signals(self, data):
        """Генерация торговых сигналов"""
        latest = data.iloc[-1]
        prev = data.iloc[-2]
        
        # Сигнал покупки: SMA_20 пересекает SMA_50 снизу вверх + RSI < 70
        buy_signal = (latest['SMA_20'] > latest['SMA_50'] and 
                     prev['SMA_20'] <= prev['SMA_50'] and 
                     latest['RSI'] < 70)
        
        # Сигнал продажи: SMA_20 пересекает SMA_50 сверху вниз + RSI > 30
        sell_signal = (latest['SMA_20'] < latest['SMA_50'] and 
                      prev['SMA_20'] >= prev['SMA_50'] and 
                      latest['RSI'] > 30)
        
        return buy_signal, sell_signal
    
    def execute_trade(self, signal_type):
        """Исполнение торговых сигналов"""
        current_positions = self.client.get_positions(self.symbol)
        
        if signal_type == "BUY" and current_positions.empty:
            # Открываем длинную позицию
            current_price = self.client.get_current_price(self.symbol)
            sl_price = current_price['ask'] * 0.99  # 1% стоп-лосс
            tp_price = current_price['ask'] * 1.02  # 2% тейк-профит
            
            result = self.client.place_order(
                symbol=self.symbol,
                order_type=mt5.ORDER_TYPE_BUY,
                volume=self.lot_size,
                sl=sl_price,
                tp=tp_price,
                comment="Auto BUY"
            )
            
            if result:
                print(f"{datetime.now()}: Открыта длинная позиция по {self.symbol}")
                
        elif signal_type == "SELL" and current_positions.empty:
            # Открываем короткую позицию
            current_price = self.client.get_current_price(self.symbol)
            sl_price = current_price['bid'] * 1.01  # 1% стоп-лосс
            tp_price = current_price['bid'] * 0.98  # 2% тейк-профит
            
            result = self.client.place_order(
                symbol=self.symbol,
                order_type=mt5.ORDER_TYPE_SELL,
                volume=self.lot_size,
                sl=sl_price,
                tp=tp_price,
                comment="Auto SELL"
            )
            
            if result:
                print(f"{datetime.now()}: Открыта короткая позиция по {self.symbol}")
    
    def run_strategy(self):
        """Основной цикл стратегии"""
        print(f"Запуск автоматизированной стратегии для {self.symbol}")
        self.running = True
        
        while self.running:
            try:
                # Получение данных
                data = self.client.get_data(self.symbol, 100)
                if data is None:
                    time.sleep(60)
                    continue
                
                # Расчет индикаторов
                data = self.calculate_indicators(data)
                
                # Генерация сигналов
                buy_signal, sell_signal = self.generate_signals(data)
                
                # Исполнение сигналов
                if buy_signal:
                    self.execute_trade("BUY")
                elif sell_signal:
                    self.execute_trade("SELL")
                
                # Вывод статуса
                account_info = mt5.account_info()
                positions = self.client.get_positions(self.symbol)
                
                print(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | "
                      f"Баланс: {account_info.balance:.2f} | "
                      f"Позиций: {len(positions)} | "
                      f"Цена: {data['Close'].iloc[-1]:.5f}")
                
                # Пауза (проверяем каждую минуту)
                time.sleep(60)
                
            except Exception as e:
                print(f"Ошибка в стратегии: {e}")
                time.sleep(30)
    
    def start(self):
        """Запуск стратегии в отдельном потоке"""
        self.thread = threading.Thread(target=self.run_strategy)
        self.thread.start()
    
    def stop(self):
        """Остановка стратегии"""
        print("Остановка стратегии...")
        self.running = False
        if hasattr(self, 'thread'):
            self.thread.join()
        print("Стратегия остановлена")

# Создание и запуск стратегии
strategy = AutomatedTradingStrategy(mt5_client, "EURUSD", 0.01)

# Запуск стратегии (раскомментируйте для реального использования)
# strategy.start()

# Для остановки стратегии
# strategy.stop()
```

### 📊 Мониторинг и управление рисками

```python
class RiskManager:
    """Менеджер рисков для автоматизированной торговли"""
    
    def __init__(self, mt5_client, max_daily_loss=100, max_positions=3):
        self.client = mt5_client
        self.max_daily_loss = max_daily_loss
        self.max_positions = max_positions
        self.daily_start_balance = None
        
    def initialize_daily_balance(self):
        """Инициализация дневного баланса"""
        account_info = mt5.account_info()
        self.daily_start_balance = account_info.balance
        print(f"Начальный баланс дня: {self.daily_start_balance:.2f}")
    
    def check_daily_loss_limit(self):
        """Проверка лимита дневных потерь"""
        if self.daily_start_balance is None:
            self.initialize_daily_balance()
            return True
        
        account_info = mt5.account_info()
        daily_pnl = account_info.balance - self.daily_start_balance
        
        if daily_pnl <= -self.max_daily_loss:
            print(f"Достигнут лимит дневных потерь: {daily_pnl:.2f}")
            return False
        
        return True
    
    def check_position_limit(self, symbol=None):
        """Проверка лимита открытых позиций"""
        positions = self.client.get_positions(symbol)
        
        if len(positions) >= self.max_positions:
            print(f"Достигнут лимит позиций: {len(positions)}")
            return False
        
        return True
    
    def check_margin_level(self, min_margin_level=100):
        """Проверка уровня маржи"""
        account_info = mt5.account_info()
        
        if account_info.margin > 0:
            margin_level = (account_info.equity / account_info.margin) * 100
            
            if margin_level < min_margin_level:
                print(f"Низкий уровень маржи: {margin_level:.2f}%")
                return False
        
        return True
    
    def emergency_close_all(self):
        """Экстренное закрытие всех позиций"""
        print("ЭКСТРЕННОЕ ЗАКРЫТИЕ ВСЕХ ПОЗИЦИЙ!")
        self.client.close_all_positions()
    
    def risk_check(self):
        """Комплексная проверка рисков"""
        checks = [
            self.check_daily_loss_limit(),
            self.check_position_limit(),
            self.check_margin_level()
        ]
        
        if not all(checks):
            print("Обнаружены риски! Принимаем защитные меры...")
            return False
        
        return True

# Интеграция риск-менеджмента в стратегию
class SafeAutomatedStrategy(AutomatedTradingStrategy):
    """Стратегия с встроенным риск-менеджментом"""
    
    def __init__(self, mt5_client, symbol, lot_size=0.1, max_daily_loss=100):
        super().__init__(mt5_client, symbol, lot_size)
        self.risk_manager = RiskManager(mt5_client, max_daily_loss)
    
    def execute_trade(self, signal_type):
        """Исполнение сигналов с проверкой рисков"""
        # Проверка рисков перед открытием позиции
        if not self.risk_manager.risk_check():
            print("Торговля заблокирована из-за рисков")
            return
        
        # Выполнение родительского метода
        super().execute_trade(signal_type)

# Безопасная стратегия
safe_strategy = SafeAutomatedStrategy(mt5_client, "EURUSD", 0.01, max_daily_loss=50)
```

### 📈 Отчетность и аналитика

```python
def generate_trading_report(mt5_client, start_date, end_date):
    """Генерация торгового отчета"""
    
    # Получение истории сделок
    deals = mt5.history_deals_get(start_date, end_date)
    
    if not deals:
        print("Сделки за период не найдены")
        return
    
    # Преобразование в DataFrame
    df = pd.DataFrame([deal._asdict() for deal in deals])
    
    # Анализ сделок
    total_deals = len(df)
    profitable_deals = len(df[df['profit'] > 0])
    losing_deals = len(df[df['profit'] < 0])
    
    total_profit = df['profit'].sum()
    avg_profit = df['profit'].mean()
    max_profit = df['profit'].max()
    max_loss = df['profit'].min()
    
    win_rate = (profitable_deals / total_deals) * 100 if total_deals > 0 else 0
    
    # Отчет
    print("=== ТОРГОВЫЙ ОТЧЕТ ===")
    print(f"Период: {start_date.strftime('%Y-%m-%d')} - {end_date.strftime('%Y-%m-%d')}")
    print(f"Всего сделок: {total_deals}")
    print(f"Прибыльных: {profitable_deals}")
    print(f"Убыточных: {losing_deals}")
    print(f"Процент выигрышей: {win_rate:.1f}%")
    print(f"Общая прибыль: {total_profit:.2f}")
    print(f"Средняя прибыль на сделку: {avg_profit:.2f}")
    print(f"Максимальная прибыль: {max_profit:.2f}")
    print(f"Максимальный убыток: {max_loss:.2f}")
    
    return df

# Генерация отчета за последний месяц
end_date = datetime.now()
start_date = end_date - timedelta(days=30)
trading_report = generate_trading_report(mt5_client, start_date, end_date)
```

## 📋 Требования
```bash
pip install MetaTrader5 pandas numpy
```

### Системные требования:
- **ОС**: Windows (MT5 работает только на Windows)
- **MetaTrader 5**: установленный терминал
- **Торговый счет**: демо или реальный счет у брокера
- **Python**: версия 3.6+ с библиотекой MetaTrader5

## 🔗 Связанные файлы
- `Chapter_08_MT5.py` - основной модуль для работы с MT5
- `Chapter_08_MT5_Applications.ipynb` - примеры приложений

## 📈 Следующий шаг
После изучения этой главы изучите **SVR (Support Vector Regression)** для улучшения предсказаний

## ⚠️ Критически важные моменты
1. **Всегда тестируйте на демо-счете** перед реальной торговлей
2. **Управление рисками обязательно** - никогда не торгуйте без стоп-лоссов
3. **Мониторинг 24/7** - автоматические системы требуют постоянного наблюдения
4. **Резервные планы** - что делать при сбое интернета/электричества/системы
5. **Регуляторные требования** - убедитесь в соответствии местному законодательству

## 💡 Лучшие практики
- Начинайте с малых объемов
- Ведите детальную статистику всех сделок
- Регулярно проверяйте и обновляйте стратегии
- Имейте план действий на чрезвычайные ситуации
- Не полагайтесь на одну стратегию - диверсифицируйте подходы
