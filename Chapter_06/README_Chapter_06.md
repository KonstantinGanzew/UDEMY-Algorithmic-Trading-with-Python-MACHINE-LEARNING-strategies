# Глава 6: Векторизованное бэктестирование

## 📝 Описание
Изучение векторизованного подхода к бэктестированию торговых стратегий. Векторизация значительно ускоряет процесс тестирования и позволяет эффективно оценивать множество стратегий.

## 🎯 Цель
Научиться проводить быстрое и эффективное бэктестирование торговых стратегий с использованием векторизованных операций pandas и numpy.

## 📚 Содержание

### ⚡ Что такое векторизованное бэктестирование?

**Традиционный подход (итеративный):**
```python
# Медленно - перебор по строкам
portfolio_value = []
for i in range(len(data)):
    # Логика расчета для каждой строки
    value = calculate_position(data.iloc[i])
    portfolio_value.append(value)
```

**Векторизованный подход:**
```python
# Быстро - операции над всем массивом
data['Returns'] = data['Close'].pct_change()
data['Strategy_Returns'] = data['Returns'] * data['Signals'].shift(1)
data['Cumulative_Returns'] = (1 + data['Strategy_Returns']).cumprod()
```

### 🚀 Преимущества векторизации
- **Скорость**: в 10-100 раз быстрее итеративных циклов
- **Читаемость**: более понятный и краткий код
- **Масштабируемость**: легко тестировать на больших данных
- **Эффективность памяти**: оптимизированные операции NumPy

### 📊 Базовый векторизованный бэктест

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def vectorized_backtest(data, signals, initial_capital=10000):
    """
    Векторизованное бэктестирование стратегии
    
    Parameters:
    data: DataFrame с ценами (должен содержать колонку 'Close')
    signals: Series с торговыми сигналами (-1, 0, 1)
    initial_capital: начальный капитал
    """
    
    # Расчет доходностей
    data = data.copy()
    data['Returns'] = data['Close'].pct_change().fillna(0)
    
    # Торговые сигналы (сдвигаем на 1 день для избежания look-ahead bias)
    data['Position'] = signals.shift(1).fillna(0)
    
    # Доходность стратегии
    data['Strategy_Returns'] = data['Returns'] * data['Position']
    
    # Кумулятивная доходность
    data['Cumulative_Returns'] = (1 + data['Strategy_Returns']).cumprod()
    data['Portfolio_Value'] = initial_capital * data['Cumulative_Returns']
    
    # Buy & Hold для сравнения
    data['BH_Returns'] = (1 + data['Returns']).cumprod()
    data['BH_Value'] = initial_capital * data['BH_Returns']
    
    return data

# Пример использования
# Предположим, у нас есть простая стратегия пересечения SMA
def sma_crossover_signals(data, short_window=20, long_window=50):
    """Сигналы стратегии пересечения скользящих средних"""
    data['SMA_Short'] = data['Close'].rolling(short_window).mean()
    data['SMA_Long'] = data['Close'].rolling(long_window).mean()
    
    # Сигналы: 1 когда короткая SMA выше длинной, -1 иначе
    signals = np.where(data['SMA_Short'] > data['SMA_Long'], 1, -1)
    return pd.Series(signals, index=data.index)

# Применение
signals = sma_crossover_signals(stock_data)
backtest_results = vectorized_backtest(stock_data, signals)
```

### 📈 Расширенные метрики производительности

```python
def calculate_performance_metrics(backtest_results, risk_free_rate=0.02):
    """Расчет метрик производительности стратегии"""
    
    strategy_returns = backtest_results['Strategy_Returns'].dropna()
    benchmark_returns = backtest_results['Returns'].dropna()
    
    # Основные метрики
    total_return = backtest_results['Cumulative_Returns'].iloc[-1] - 1
    annual_return = (1 + total_return) ** (252 / len(strategy_returns)) - 1
    
    # Волатильность
    volatility = strategy_returns.std() * np.sqrt(252)
    
    # Коэффициент Шарпа
    excess_returns = annual_return - risk_free_rate
    sharpe_ratio = excess_returns / volatility if volatility > 0 else 0
    
    # Коэффициент Сортино (только негативная волатильность)
    negative_returns = strategy_returns[strategy_returns < 0]
    downside_deviation = negative_returns.std() * np.sqrt(252)
    sortino_ratio = excess_returns / downside_deviation if downside_deviation > 0 else 0
    
    # Максимальная просадка
    rolling_max = backtest_results['Portfolio_Value'].expanding().max()
    drawdown = (backtest_results['Portfolio_Value'] - rolling_max) / rolling_max
    max_drawdown = drawdown.min()
    
    # Calmar Ratio
    calmar_ratio = annual_return / abs(max_drawdown) if max_drawdown != 0 else 0
    
    # Бета и Альфа относительно рынка
    covariance = np.cov(strategy_returns, benchmark_returns)[0][1]
    market_variance = np.var(benchmark_returns)
    beta = covariance / market_variance if market_variance > 0 else 0
    
    market_annual_return = (1 + benchmark_returns.mean()) ** 252 - 1
    alpha = annual_return - (risk_free_rate + beta * (market_annual_return - risk_free_rate))
    
    # Процент выигрышных сделок
    winning_trades = (strategy_returns > 0).sum()
    total_trades = len(strategy_returns[strategy_returns != 0])
    win_rate = winning_trades / total_trades if total_trades > 0 else 0
    
    metrics = {
        'Total Return': f"{total_return:.2%}",
        'Annual Return': f"{annual_return:.2%}",
        'Volatility': f"{volatility:.2%}",
        'Sharpe Ratio': f"{sharpe_ratio:.2f}",
        'Sortino Ratio': f"{sortino_ratio:.2f}",
        'Max Drawdown': f"{max_drawdown:.2%}",
        'Calmar Ratio': f"{calmar_ratio:.2f}",
        'Beta': f"{beta:.2f}",
        'Alpha': f"{alpha:.2%}",
        'Win Rate': f"{win_rate:.2%}",
        'Total Trades': total_trades
    }
    
    return metrics

# Расчет метрик
performance_metrics = calculate_performance_metrics(backtest_results)
for metric, value in performance_metrics.items():
    print(f"{metric}: {value}")
```

### 📊 Анализ просадки (Drawdown Analysis)

```python
def analyze_drawdowns(portfolio_values):
    """Детальный анализ просадок"""
    
    # Расчет просадки
    rolling_max = portfolio_values.expanding().max()
    drawdown = (portfolio_values - rolling_max) / rolling_max
    
    # Идентификация периодов просадки
    is_drawdown = drawdown < 0
    drawdown_periods = []
    
    in_drawdown = False
    start_date = None
    
    for date, in_dd in is_drawdown.items():
        if in_dd and not in_drawdown:
            # Начало просадки
            in_drawdown = True
            start_date = date
        elif not in_dd and in_drawdown:
            # Конец просадки
            in_drawdown = False
            end_date = date
            
            period_drawdown = drawdown[start_date:end_date]
            min_drawdown = period_drawdown.min()
            duration = len(period_drawdown)
            
            drawdown_periods.append({
                'Start': start_date,
                'End': end_date,
                'Duration': duration,
                'Max_Drawdown': min_drawdown
            })
    
    # Статистика просадок
    if drawdown_periods:
        drawdown_df = pd.DataFrame(drawdown_periods)
        
        print("=== АНАЛИЗ ПРОСАДОК ===")
        print(f"Количество периодов просадки: {len(drawdown_periods)}")
        print(f"Средняя длительность: {drawdown_df['Duration'].mean():.1f} дней")
        print(f"Максимальная длительность: {drawdown_df['Duration'].max()} дней")
        print(f"Средняя просадка: {drawdown_df['Max_Drawdown'].mean():.2%}")
        print(f"Максимальная просадка: {drawdown_df['Max_Drawdown'].min():.2%}")
        
        return drawdown_df, drawdown
    
    return None, drawdown

# Анализ просадок
drawdown_periods, drawdown_series = analyze_drawdowns(backtest_results['Portfolio_Value'])
```

### 🎯 Универсальная функция бэктестирования

```python
class VectorizedBacktester:
    """Универсальный класс для векторизованного бэктестирования"""
    
    def __init__(self, data, initial_capital=10000, commission=0.001):
        self.data = data.copy()
        self.initial_capital = initial_capital
        self.commission = commission
        self.results = None
    
    def run_backtest(self, signals, name="Strategy"):
        """Запуск бэктестирования"""
        
        # Подготовка данных
        df = self.data.copy()
        df['Returns'] = df['Close'].pct_change().fillna(0)
        df['Signals'] = signals
        df['Position'] = signals.shift(1).fillna(0)
        
        # Учет комиссии при изменении позиции
        df['Position_Change'] = df['Position'].diff().fillna(0)
        df['Commission'] = np.abs(df['Position_Change']) * self.commission
        
        # Доходность стратегии (с учетом комиссии)
        df['Gross_Returns'] = df['Returns'] * df['Position']
        df['Net_Returns'] = df['Gross_Returns'] - df['Commission']
        
        # Кумулятивная доходность
        df['Cumulative_Returns'] = (1 + df['Net_Returns']).cumprod()
        df['Portfolio_Value'] = self.initial_capital * df['Cumulative_Returns']
        
        # Benchmark (Buy & Hold)
        df['BH_Cumulative'] = (1 + df['Returns']).cumprod()
        df['BH_Value'] = self.initial_capital * df['BH_Cumulative']
        
        self.results = df
        return df
    
    def plot_results(self, figsize=(15, 10)):
        """Визуализация результатов"""
        if self.results is None:
            print("Сначала запустите бэктестирование!")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        
        # График 1: Стоимость портфеля
        axes[0, 0].plot(self.results.index, self.results['Portfolio_Value'], 
                       label='Strategy', linewidth=2)
        axes[0, 0].plot(self.results.index, self.results['BH_Value'], 
                       label='Buy & Hold', alpha=0.7)
        axes[0, 0].set_title('Portfolio Value Over Time')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # График 2: Просадка
        rolling_max = self.results['Portfolio_Value'].expanding().max()
        drawdown = (self.results['Portfolio_Value'] - rolling_max) / rolling_max
        
        axes[0, 1].fill_between(self.results.index, drawdown, 0, 
                               color='red', alpha=0.3)
        axes[0, 1].plot(self.results.index, drawdown, color='red')
        axes[0, 1].set_title('Drawdown')
        axes[0, 1].set_ylabel('Drawdown %')
        axes[0, 1].grid(True)
        
        # График 3: Распределение доходностей
        axes[1, 0].hist(self.results['Net_Returns'], bins=50, alpha=0.7, 
                       density=True, label='Strategy')
        axes[1, 0].hist(self.results['Returns'], bins=50, alpha=0.7, 
                       density=True, label='Benchmark')
        axes[1, 0].set_title('Returns Distribution')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
        
        # График 4: Кумулятивная доходность (лог-шкала)
        axes[1, 1].semilogy(self.results.index, self.results['Cumulative_Returns'], 
                           label='Strategy')
        axes[1, 1].semilogy(self.results.index, self.results['BH_Cumulative'], 
                           label='Buy & Hold')
        axes[1, 1].set_title('Cumulative Returns (Log Scale)')
        axes[1, 1].legend()
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        plt.show()
    
    def get_performance_summary(self):
        """Сводка производительности"""
        if self.results is None:
            print("Сначала запустите бэктестирование!")
            return None
        
        return calculate_performance_metrics(self.results)

# Пример использования
backtester = VectorizedBacktester(stock_data, initial_capital=10000, commission=0.001)
results = backtester.run_backtest(signals)
metrics = backtester.get_performance_summary()
backtester.plot_results()
```

### 🔄 Оптимизация параметров

```python
def optimize_sma_strategy(data, short_range=(5, 30), long_range=(20, 100), step=5):
    """Оптимизация параметров стратегии SMA"""
    
    best_sharpe = -np.inf
    best_params = None
    results = []
    
    for short_window in range(short_range[0], short_range[1] + 1, step):
        for long_window in range(long_range[0], long_range[1] + 1, step):
            
            if short_window >= long_window:
                continue
            
            # Генерация сигналов
            signals = sma_crossover_signals(data, short_window, long_window)
            
            # Бэктестирование
            backtester = VectorizedBacktester(data)
            backtest_results = backtester.run_backtest(signals)
            
            # Расчет Sharpe ratio
            strategy_returns = backtest_results['Net_Returns']
            annual_return = strategy_returns.mean() * 252
            volatility = strategy_returns.std() * np.sqrt(252)
            sharpe = annual_return / volatility if volatility > 0 else 0
            
            results.append({
                'Short_Window': short_window,
                'Long_Window': long_window,
                'Sharpe_Ratio': sharpe,
                'Annual_Return': annual_return,
                'Volatility': volatility
            })
            
            if sharpe > best_sharpe:
                best_sharpe = sharpe
                best_params = (short_window, long_window)
    
    results_df = pd.DataFrame(results)
    
    print(f"Лучшие параметры: SMA({best_params[0]}, {best_params[1]})")
    print(f"Лучший Sharpe Ratio: {best_sharpe:.2f}")
    
    return results_df, best_params

# Оптимизация
optimization_results, best_params = optimize_sma_strategy(stock_data)
```

## 📋 Требования
```bash
pip install pandas numpy matplotlib seaborn
```

## 🔗 Связанные файлы
- `Chapter_06_Vectorized_Backtesting.ipynb` - основной файл с примерами

## 📈 Следующий шаг
После изучения этой главы переходите к **Главе 7: SVM для предсказания цен акций**

## ⚠️ Важные моменты
1. **Look-ahead bias**: всегда сдвигайте сигналы на один период
2. **Реалистичные комиссии**: учитывайте транзакционные издержки
3. **Проскальзывание**: в реальности цена исполнения может отличаться
4. **Переобучение**: тестируйте на out-of-sample данных
5. **Статистическая значимость**: проводите множественные тесты

## 💡 Лучшие практики
- Используйте walk-forward анализ для временных рядов
- Тестируйте стратегии на разных рыночных условиях
- Применяйте bootstrap для оценки статистической значимости
- Сравнивайте с релевантными бенчмарками
- Документируйте все допущения и ограничения
