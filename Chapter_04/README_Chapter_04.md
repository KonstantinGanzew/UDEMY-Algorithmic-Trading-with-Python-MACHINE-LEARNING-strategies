# Глава 4: Инженерия признаков

## 📝 Описание
Создание технических индикаторов и признаков для машинного обучения в алгоритмической торговле. Качественная инженерия признаков - ключ к успешным торговым стратегиям.

## 🎯 Цель
Научиться создавать технические индикаторы вручную и с помощью библиотек, подготавливать данные для моделей машинного обучения.

## 📚 Содержание

### 📊 Простая скользящая средняя (SMA)
Базовый индикатор тренда, рассчитывается как среднее значение цены за определенный период.

```python
import pandas as pd
import numpy as np

def simple_moving_average(prices, window):
    """Расчет простой скользящей средней"""
    return prices.rolling(window=window).mean()

# Применение
data['SMA_20'] = simple_moving_average(data['Close'], 20)
data['SMA_50'] = simple_moving_average(data['Close'], 50)

# Сигналы пересечения
data['SMA_Signal'] = np.where(data['SMA_20'] > data['SMA_50'], 1, -1)
```

### 📈 Скользящее стандартное отклонение (MSD)
Мера волатильности, показывает насколько цены отклоняются от среднего значения.

```python
def moving_standard_deviation(prices, window):
    """Расчет скользящего стандартного отклонения"""
    return prices.rolling(window=window).std()

# Применение
data['MSD_20'] = moving_standard_deviation(data['Close'], 20)

# Полосы Боллинджера
data['BB_Upper'] = data['SMA_20'] + (data['MSD_20'] * 2)
data['BB_Lower'] = data['SMA_20'] - (data['MSD_20'] * 2)
data['BB_Position'] = (data['Close'] - data['BB_Lower']) / (data['BB_Upper'] - data['BB_Lower'])
```

### ⚡ Экспоненциальная скользящая средняя (EMA)
```python
def exponential_moving_average(prices, window):
    """Расчет экспоненциальной скользящей средней"""
    return prices.ewm(span=window, adjust=False).mean()

data['EMA_12'] = exponential_moving_average(data['Close'], 12)
data['EMA_26'] = exponential_moving_average(data['Close'], 26)

# MACD
data['MACD'] = data['EMA_12'] - data['EMA_26']
data['MACD_Signal'] = exponential_moving_average(data['MACD'], 9)
data['MACD_Histogram'] = data['MACD'] - data['MACD_Signal']
```

### 🔧 Библиотека TA - Технический анализ
Автоматическое создание множества технических индикаторов.

```python
import ta

# Установка
# pip install ta

def create_all_indicators(df):
    """Создание всех технических индикаторов"""
    # Добавляем все индикаторы ta
    df = ta.add_all_ta_features(
        df, 
        open="Open", 
        high="High", 
        low="Low", 
        close="Close", 
        volume="Volume",
        fillna=True
    )
    return df

# Применение
data_with_indicators = create_all_indicators(data.copy())
print(f"Исходных колонок: {len(data.columns)}")
print(f"С индикаторами: {len(data_with_indicators.columns)}")
print(f"Добавлено индикаторов: {len(data_with_indicators.columns) - len(data.columns)}")
```

### 📊 Популярные индикаторы ta
```python
# Индикаторы тренда
data['SMA_10'] = ta.trend.sma_indicator(data['Close'], window=10)
data['EMA_10'] = ta.trend.ema_indicator(data['Close'], window=10)
data['MACD'] = ta.trend.macd(data['Close'])
data['ADX'] = ta.trend.adx(data['High'], data['Low'], data['Close'])

# Индикаторы волатильности
data['BB_High'] = ta.volatility.bollinger_hband(data['Close'])
data['BB_Low'] = ta.volatility.bollinger_lband(data['Close'])
data['ATR'] = ta.volatility.average_true_range(data['High'], data['Low'], data['Close'])

# Осцилляторы
data['RSI'] = ta.momentum.rsi(data['Close'])
data['Stochastic'] = ta.momentum.stoch(data['High'], data['Low'], data['Close'])
data['Williams_R'] = ta.momentum.williams_r(data['High'], data['Low'], data['Close'])

# Объемные индикаторы
data['OBV'] = ta.volume.on_balance_volume(data['Close'], data['Volume'])
data['VWAP'] = ta.volume.volume_weighted_average_price(
    data['High'], data['Low'], data['Close'], data['Volume']
)
```

## 🧠 Создание признаков для ML

### 💹 Ценовые признаки
```python
def create_price_features(df):
    """Создание ценовых признаков"""
    # Доходности
    df['Returns'] = df['Close'].pct_change()
    df['Log_Returns'] = np.log(df['Close'] / df['Close'].shift(1))
    
    # Диапазоны
    df['High_Low_Pct'] = (df['High'] - df['Low']) / df['Close']
    df['Open_Close_Pct'] = (df['Close'] - df['Open']) / df['Open']
    
    # Гэпы
    df['Gap'] = (df['Open'] - df['Close'].shift(1)) / df['Close'].shift(1)
    
    # Ценовые позиции
    df['Close_Position'] = (df['Close'] - df['Low']) / (df['High'] - df['Low'])
    
    return df
```

### 📈 Лаговые признаки
```python
def create_lag_features(df, periods=[1, 2, 3, 5, 10]):
    """Создание лаговых признаков"""
    for period in periods:
        df[f'Close_Lag_{period}'] = df['Close'].shift(period)
        df[f'Returns_Lag_{period}'] = df['Returns'].shift(period)
        df[f'Volume_Lag_{period}'] = df['Volume'].shift(period)
    
    return df
```

### 📊 Статистические признаки
```python
def create_statistical_features(df, windows=[5, 10, 20, 50]):
    """Создание статистических признаков"""
    for window in windows:
        # Скользящие статистики
        df[f'Mean_{window}'] = df['Close'].rolling(window).mean()
        df[f'Std_{window}'] = df['Close'].rolling(window).std()
        df[f'Min_{window}'] = df['Close'].rolling(window).min()
        df[f'Max_{window}'] = df['Close'].rolling(window).max()
        df[f'Median_{window}'] = df['Close'].rolling(window).median()
        
        # Позиция относительно диапазона
        df[f'Position_{window}'] = (df['Close'] - df[f'Min_{window}']) / (df[f'Max_{window}'] - df[f'Min_{window}'])
        
        # Z-score
        df[f'Zscore_{window}'] = (df['Close'] - df[f'Mean_{window}']) / df[f'Std_{window}']
    
    return df
```

### 🕒 Временные признаки
```python
def create_time_features(df):
    """Создание временных признаков"""
    df['Year'] = df.index.year
    df['Month'] = df.index.month
    df['Day'] = df.index.day
    df['DayOfWeek'] = df.index.dayofweek
    df['DayOfYear'] = df.index.dayofyear
    df['WeekOfYear'] = df.index.isocalendar().week
    df['Quarter'] = df.index.quarter
    
    # Циклические признаки
    df['Month_Sin'] = np.sin(2 * np.pi * df['Month'] / 12)
    df['Month_Cos'] = np.cos(2 * np.pi * df['Month'] / 12)
    df['DayOfWeek_Sin'] = np.sin(2 * np.pi * df['DayOfWeek'] / 7)
    df['DayOfWeek_Cos'] = np.cos(2 * np.pi * df['DayOfWeek'] / 7)
    
    return df
```

## 🎯 Готовый пайплайн обработки
```python
def create_features_pipeline(df):
    """Полный пайплайн создания признаков"""
    # Копируем данные
    result = df.copy()
    
    # Создаем базовые признаки
    result = create_price_features(result)
    result = create_lag_features(result)
    result = create_statistical_features(result)
    result = create_time_features(result)
    
    # Добавляем технические индикаторы
    result = create_all_indicators(result)
    
    # Удаляем строки с NaN
    result = result.dropna()
    
    print(f"Создано признаков: {len(result.columns)}")
    print(f"Период данных: {len(result)} дней")
    
    return result

# Применение
features_data = create_features_pipeline(data)
```

## 📊 Анализ важности признаков
```python
from sklearn.feature_selection import mutual_info_regression
from sklearn.ensemble import RandomForestRegressor

def analyze_feature_importance(df, target_col='Returns'):
    """Анализ важности признаков"""
    # Подготовка данных
    features = df.select_dtypes(include=[np.number]).drop(columns=[target_col])
    target = df[target_col].shift(-1)  # Предсказываем следующий день
    
    # Удаляем NaN
    mask = ~(features.isnull().any(axis=1) | target.isnull())
    X = features[mask]
    y = target[mask]
    
    # Random Forest важность
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X, y)
    rf_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': rf.feature_importances_
    }).sort_values('importance', ascending=False)
    
    # Mutual Information
    mi_scores = mutual_info_regression(X, y, random_state=42)
    mi_importance = pd.DataFrame({
        'feature': X.columns,
        'mutual_info': mi_scores
    }).sort_values('mutual_info', ascending=False)
    
    return rf_importance.head(20), mi_importance.head(20)

# Анализ
rf_top, mi_top = analyze_feature_importance(features_data)
print("Топ-20 признаков по Random Forest:")
print(rf_top)
```

## 📋 Требования
```bash
pip install pandas numpy ta scikit-learn
```

## 🔗 Связанные файлы
- `Chapter_04_Features_Engineering.ipynb` - основной файл с примерами

## 📈 Следующий шаг
После изучения этой главы переходите к **Главе 5: Линейная регрессия для предсказания цен акций**

## 💡 Лучшие практики
1. **Избегайте заглядывания в будущее** (look-ahead bias)
2. **Нормализуйте признаки** для машинного обучения
3. **Удаляйте высококоррелирующие признаки**
4. **Создавайте доменно-специфичные признаки** для финансов
5. **Валидируйте признаки** на out-of-sample данных
