# Глава 3: Импорт данных

## 📝 Описание
Изучение методов получения финансовых данных для алгоритмической торговли. Импорт данных - критически важный этап, поскольку качество данных напрямую влияет на прибыльность стратегий.

## 🎯 Цель
Научиться получать качественные финансовые данные из различных источников, с упором на Yahoo Finance API.

## ⚠️ Важные предупреждения
- **Качество данных Yahoo Finance** может быть низким для некоторых активов
- **ОБЯЗАТЕЛЬНО проверяйте** стратегии на данных вашего брокера
- **Все названия тикеров** должны соответствовать Yahoo Finance

## 📚 Содержание

### 📊 Yahoo Finance Library
Основной способ получения бесплатных финансовых данных.

```python
import yfinance as yf
import pandas as pd

# Загрузка данных одной акции
ticker = "AAPL"
data = yf.download(ticker, start="2020-01-01", end="2023-12-31")
print(data.head())

# Загрузка данных нескольких акций
tickers = ["AAPL", "GOOGL", "MSFT", "TSLA"]
data = yf.download(tickers, start="2020-01-01", end="2023-12-31")

# Информация о компании
apple = yf.Ticker("AAPL")
info = apple.info
print(f"Название: {info['longName']}")
print(f"Сектор: {info['sector']}")
print(f"Рыночная капитализация: {info['marketCap']:,}")
```

### 📈 Типы данных
```python
# OHLCV данные (Open, High, Low, Close, Volume)
data.columns  # ['Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume']

# Базовый анализ
print(f"Период данных: {data.index[0]} - {data.index[-1]}")
print(f"Количество торговых дней: {len(data)}")
print(f"Средний объем торгов: {data['Volume'].mean():,.0f}")

# Проверка на пропущенные значения
missing_data = data.isnull().sum()
print("Пропущенные данные:")
print(missing_data)
```

### 🔧 Обработка данных
```python
# Очистка данных
def clean_financial_data(df):
    """Очистка финансовых данных"""
    # Удаление пропущенных значений
    df = df.dropna()
    
    # Удаление дней с нулевым объемом
    df = df[df['Volume'] > 0]
    
    # Проверка на аномальные значения
    for col in ['Open', 'High', 'Low', 'Close']:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        df = df[~((df[col] < (Q1 - 1.5 * IQR)) | (df[col] > (Q3 + 1.5 * IQR)))]
    
    return df

# Применение очистки
clean_data = clean_financial_data(data)
```

### 🌍 Различные рынки
```python
# Американские акции
us_stocks = ["AAPL", "GOOGL", "MSFT", "AMZN"]

# Криптовалюты
crypto = ["BTC-USD", "ETH-USD", "ADA-USD"]

# Валютные пары
forex = ["EURUSD=X", "GBPUSD=X", "USDJPY=X"]

# Товары
commodities = ["GC=F", "CL=F", "SI=F"]  # Золото, нефть, серебро

# ETF
etfs = ["SPY", "QQQ", "IWM", "EEM"]

# Загрузка всех категорий
all_tickers = us_stocks + crypto + forex + commodities + etfs
portfolio_data = yf.download(all_tickers, start="2020-01-01", end="2023-12-31")
```

## 🔄 Альтернативные источники данных

### 1. Alpha Vantage
```python
import requests

def get_alpha_vantage_data(symbol, api_key):
    """Получение данных из Alpha Vantage"""
    url = f"https://www.alphavantage.co/query"
    params = {
        'function': 'TIME_SERIES_DAILY',
        'symbol': symbol,
        'apikey': api_key,
        'outputsize': 'full'
    }
    response = requests.get(url, params=params)
    return response.json()
```

### 2. Quandl
```python
import quandl

# Получение данных экономических показателей
gdp_data = quandl.get("FRED/GDP", start_date="2010-01-01")
```

### 3. Broker APIs
- **Interactive Brokers**: ib_insync
- **Alpaca**: alpaca-trade-api
- **TD Ameritrade**: tda-api

## 📊 Практические примеры

### Создание торговой вселенной
```python
# S&P 500 компании
sp500_tickers = [
    "AAPL", "MSFT", "AMZN", "GOOGL", "GOOG", "META", "TSLA", "BRK-B",
    "UNH", "JNJ", "V", "PG", "JPM", "HD", "CVX", "MA", "BAC", "ABBV",
    "PFE", "AVGO"
]

def create_trading_universe(tickers, start_date, end_date):
    """Создание торговой вселенной"""
    data = {}
    for ticker in tickers:
        try:
            df = yf.download(ticker, start=start_date, end=end_date)
            if len(df) > 252:  # Минимум год данных
                data[ticker] = df
                print(f"✓ {ticker}: {len(df)} дней данных")
        except Exception as e:
            print(f"✗ Ошибка загрузки {ticker}: {e}")
    
    return data

# Использование
trading_universe = create_trading_universe(
    sp500_tickers, 
    "2020-01-01", 
    "2023-12-31"
)
```

## ⚡ Оптимизация загрузки
```python
import time
from concurrent.futures import ThreadPoolExecutor

def download_with_retry(ticker, start, end, max_retries=3):
    """Загрузка с повторными попытками"""
    for attempt in range(max_retries):
        try:
            data = yf.download(ticker, start=start, end=end)
            if not data.empty:
                return ticker, data
        except Exception as e:
            print(f"Попытка {attempt + 1} для {ticker}: {e}")
            time.sleep(1)
    return ticker, None

def parallel_download(tickers, start_date, end_date):
    """Параллельная загрузка данных"""
    with ThreadPoolExecutor(max_workers=5) as executor:
        results = executor.map(
            lambda t: download_with_retry(t, start_date, end_date),
            tickers
        )
    
    return {ticker: data for ticker, data in results if data is not None}
```

## 📋 Требования
```bash
pip install yfinance pandas numpy requests
```

## 🔗 Связанные файлы
- `Chapter_03__Import_the_data.ipynb` - основной файл с примерами
- `assets.csv` - пример файла с данными

## 📈 Следующий шаг
После изучения этой главы переходите к **Главе 4: Инженерия признаков**

## 💡 Лучшие практики
1. **Всегда проверяйте качество данных** перед использованием
2. **Сохраняйте данные локально** для повторного использования
3. **Используйте несколько источников** для критически важных стратегий
4. **Обновляйте данные регулярно** для актуальных стратегий
5. **Учитывайте корпоративные действия** (дивиденды, сплиты)
