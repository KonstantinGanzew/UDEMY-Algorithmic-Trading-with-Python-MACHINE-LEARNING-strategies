# Глава 5: Линейная регрессия для предсказания цен акций

## 📝 Описание
Применение алгоритма линейной регрессии для предсказания цен акций и создания торговых стратегий. Изучение теоретических основ и практической реализации.

## 🎯 Цель
Понять принципы работы линейной регрессии и научиться создавать торговые стратегии на основе предсказаний модели.

## 📚 Содержание

### 🧮 Теория линейной регрессии

#### Математическая основа
Линейная регрессия ищет наилучшую прямую линию, описывающую зависимость между признаками и целевой переменной:

```
y = β₀ + β₁x₁ + β₂x₂ + ... + βₙxₙ + ε
```

Где:
- `y` - целевая переменная (цена акции)
- `β₀` - свободный член (intercept)
- `β₁, β₂, ..., βₙ` - коэффициенты регрессии
- `x₁, x₂, ..., xₙ` - признаки (технические индикаторы)
- `ε` - случайная ошибка

#### Метод наименьших квадратов
Алгоритм минимизирует сумму квадратов ошибок:

```
MSE = 1/n * Σ(yᵢ - ŷᵢ)²
```

### 🔧 Практическая реализация

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

# Подготовка данных для регрессии
def prepare_regression_data(df, target_days=1):
    """Подготовка данных для предсказания цен"""
    # Создаем целевую переменную (цена через target_days дней)
    df[f'Target_Price_{target_days}'] = df['Close'].shift(-target_days)
    
    # Выбираем признаки (технические индикаторы)
    feature_columns = [
        'SMA_10', 'SMA_20', 'SMA_50', 
        'RSI', 'MACD', 'BB_Position',
        'ATR', 'Volume_Ratio', 'Returns_5d'
    ]
    
    # Убираем строки с NaN
    clean_df = df.dropna()
    
    X = clean_df[feature_columns]
    y = clean_df[f'Target_Price_{target_days}']
    
    return X, y, clean_df

# Обучение модели
X, y, data = prepare_regression_data(features_data)

# Разделение данных
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=False
)

# Создание и обучение модели
model = LinearRegression()
model.fit(X_train, y_train)

# Предсказания
y_pred_train = model.predict(X_train)
y_pred_test = model.predict(X_test)

print(f"R² на обучающей выборке: {r2_score(y_train, y_pred_train):.4f}")
print(f"R² на тестовой выборке: {r2_score(y_test, y_pred_test):.4f}")
print(f"RMSE на тестовой выборке: {np.sqrt(mean_squared_error(y_test, y_pred_test)):.4f}")
```

### 📊 Анализ коэффициентов
```python
def analyze_coefficients(model, feature_names):
    """Анализ важности признаков"""
    coefficients = pd.DataFrame({
        'Feature': feature_names,
        'Coefficient': model.coef_,
        'Abs_Coefficient': np.abs(model.coef_)
    }).sort_values('Abs_Coefficient', ascending=False)
    
    print("Важность признаков (по абсолютному значению коэффициента):")
    print(coefficients)
    
    # Визуализация
    plt.figure(figsize=(10, 6))
    plt.barh(coefficients['Feature'], coefficients['Coefficient'])
    plt.title('Коэффициенты линейной регрессии')
    plt.xlabel('Значение коэффициента')
    plt.tight_layout()
    plt.show()
    
    return coefficients

coefficients_analysis = analyze_coefficients(model, X.columns)
```

### 📈 Создание торговой стратегии

```python
class LinearRegressionStrategy:
    def __init__(self, model, feature_columns, threshold=0.02):
        self.model = model
        self.feature_columns = feature_columns
        self.threshold = threshold  # Минимальное изменение цены для сигнала
    
    def generate_signals(self, df):
        """Генерация торговых сигналов"""
        # Предсказания модели
        X = df[self.feature_columns].fillna(method='ffill')
        predictions = self.model.predict(X)
        
        # Ожидаемое изменение цены
        current_price = df['Close'].values
        expected_return = (predictions - current_price) / current_price
        
        # Генерация сигналов
        signals = np.where(expected_return > self.threshold, 1,    # Покупка
                  np.where(expected_return < -self.threshold, -1,  # Продажа
                          0))  # Удержание
        
        results = pd.DataFrame({
            'Date': df.index,
            'Close': df['Close'],
            'Prediction': predictions,
            'Expected_Return': expected_return,
            'Signal': signals
        })
        
        return results

# Применение стратегии
strategy = LinearRegressionStrategy(model, X.columns, threshold=0.01)
signals = strategy.generate_signals(data)

# Анализ сигналов
signal_counts = signals['Signal'].value_counts()
print("Распределение сигналов:")
print(f"Покупка (1): {signal_counts.get(1, 0)}")
print(f"Удержание (0): {signal_counts.get(0, 0)}")
print(f"Продажа (-1): {signal_counts.get(-1, 0)}")
```

### 💰 Бэктестирование стратегии

```python
def backtest_regression_strategy(signals_df, initial_capital=10000, transaction_cost=0.001):
    """Бэктестирование стратегии линейной регрессии"""
    df = signals_df.copy()
    
    # Инициализация
    df['Position'] = 0
    df['Holdings'] = 0
    df['Cash'] = initial_capital
    df['Total'] = initial_capital
    df['Returns'] = 0
    
    position = 0
    cash = initial_capital
    
    for i in range(1, len(df)):
        signal = df.iloc[i]['Signal']
        price = df.iloc[i]['Close']
        prev_price = df.iloc[i-1]['Close']
        
        # Изменение позиции
        if signal == 1 and position <= 0:  # Покупка
            shares_to_buy = cash / price * (1 - transaction_cost)
            position = shares_to_buy
            cash = 0
        elif signal == -1 and position > 0:  # Продажа
            cash = position * price * (1 - transaction_cost)
            position = 0
        
        # Обновление портфеля
        df.iloc[i, df.columns.get_loc('Position')] = position
        df.iloc[i, df.columns.get_loc('Holdings')] = position * price
        df.iloc[i, df.columns.get_loc('Cash')] = cash
        df.iloc[i, df.columns.get_loc('Total')] = cash + position * price
        
        # Доходность
        if i > 0:
            df.iloc[i, df.columns.get_loc('Returns')] = \
                (df.iloc[i]['Total'] - df.iloc[i-1]['Total']) / df.iloc[i-1]['Total']
    
    return df

# Бэктестирование
backtest_results = backtest_regression_strategy(signals)

# Метрики производительности
total_return = (backtest_results['Total'].iloc[-1] - backtest_results['Total'].iloc[0]) / backtest_results['Total'].iloc[0]
annual_return = (1 + total_return) ** (252 / len(backtest_results)) - 1
volatility = backtest_results['Returns'].std() * np.sqrt(252)
sharpe_ratio = annual_return / volatility if volatility > 0 else 0

# Buy & Hold для сравнения
buy_hold_return = (backtest_results['Close'].iloc[-1] - backtest_results['Close'].iloc[0]) / backtest_results['Close'].iloc[0]
buy_hold_annual = (1 + buy_hold_return) ** (252 / len(backtest_results)) - 1

print("=== РЕЗУЛЬТАТЫ БЭКТЕСТИРОВАНИЯ ===")
print(f"Общая доходность стратегии: {total_return:.2%}")
print(f"Годовая доходность стратегии: {annual_return:.2%}")
print(f"Волатильность: {volatility:.2%}")
print(f"Коэффициент Шарпа: {sharpe_ratio:.2f}")
print(f"\nBuy & Hold доходность: {buy_hold_return:.2%}")
print(f"Buy & Hold годовая: {buy_hold_annual:.2%}")
print(f"Превышение над Buy & Hold: {(annual_return - buy_hold_annual):.2%}")
```

### 📊 Визуализация результатов

```python
def plot_strategy_performance(backtest_results):
    """Визуализация производительности стратегии"""
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(15, 12))
    
    # График 1: Цена и сигналы
    ax1.plot(backtest_results.index, backtest_results['Close'], label='Цена', alpha=0.7)
    ax1.plot(backtest_results.index, backtest_results['Prediction'], label='Предсказание', alpha=0.7)
    
    # Сигналы покупки и продажи
    buy_signals = backtest_results[backtest_results['Signal'] == 1]
    sell_signals = backtest_results[backtest_results['Signal'] == -1]
    
    ax1.scatter(buy_signals.index, buy_signals['Close'], color='green', marker='^', s=100, label='Покупка')
    ax1.scatter(sell_signals.index, sell_signals['Close'], color='red', marker='v', s=100, label='Продажа')
    
    ax1.set_title('Цена акции, предсказания и торговые сигналы')
    ax1.legend()
    ax1.grid(True)
    
    # График 2: Стоимость портфеля
    ax2.plot(backtest_results.index, backtest_results['Total'], label='Стратегия', linewidth=2)
    
    # Buy & Hold для сравнения
    buy_hold_value = backtest_results['Close'] / backtest_results['Close'].iloc[0] * backtest_results['Total'].iloc[0]
    ax2.plot(backtest_results.index, buy_hold_value, label='Buy & Hold', alpha=0.7)
    
    ax2.set_title('Сравнение производительности')
    ax2.legend()
    ax2.grid(True)
    
    # График 3: Drawdown
    rolling_max = backtest_results['Total'].expanding().max()
    drawdown = (backtest_results['Total'] - rolling_max) / rolling_max
    ax3.fill_between(backtest_results.index, drawdown, 0, color='red', alpha=0.3)
    ax3.plot(backtest_results.index, drawdown, color='red')
    ax3.set_title('Просадка портфеля')
    ax3.set_ylabel('Drawdown')
    ax3.grid(True)
    
    plt.tight_layout()
    plt.show()

plot_strategy_performance(backtest_results)
```

### 🔍 Продвинутые техники

#### Регуляризация
```python
from sklearn.linear_model import Ridge, Lasso, ElasticNet

# Ridge регрессия (L2 регуляризация)
ridge_model = Ridge(alpha=1.0)
ridge_model.fit(X_train, y_train)

# Lasso регрессия (L1 регуляризация)
lasso_model = Lasso(alpha=0.1)
lasso_model.fit(X_train, y_train)

# ElasticNet (комбинация L1 и L2)
elastic_model = ElasticNet(alpha=0.1, l1_ratio=0.5)
elastic_model.fit(X_train, y_train)
```

#### Полиномиальные признаки
```python
from sklearn.preprocessing import PolynomialFeatures

# Создание полиномиальных признаков
poly_features = PolynomialFeatures(degree=2, include_bias=False)
X_poly = poly_features.fit_transform(X_train)

# Обучение модели с полиномиальными признаками
poly_model = LinearRegression()
poly_model.fit(X_poly, y_train)
```

## 📋 Требования
```bash
pip install scikit-learn pandas numpy matplotlib seaborn
```

## 🔗 Связанные файлы
- `Chapter_05_Linear_Regression_to_predict_stock_prices.ipynb` - основной файл с примерами

## 📈 Следующий шаг
После изучения этой главы переходите к **Главе 6: Векторизованное бэктестирование**

## ⚠️ Важные замечания
1. **Линейная регрессия предполагает линейные отношения** между признаками и целевой переменной
2. **Финансовые данные часто нелинейны** и содержат шум
3. **Проверяйте предположения регрессии**: нормальность остатков, гомоскедастичность
4. **Избегайте переобучения** с помощью кросс-валидации
5. **Учитывайте транзакционные издержки** в реальной торговле

## 💡 Лучшие практики
- Используйте регуляризацию для предотвращения переобучения
- Применяйте walk-forward анализ для временных рядов
- Комбинируйте с другими алгоритмами (ансамбли)
- Регулярно переобучайте модель на свежих данных
- Тестируйте на out-of-sample периодах
