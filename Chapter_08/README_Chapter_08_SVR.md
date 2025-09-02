# Глава 8: Support Vector Regression (SVR) - Продвинутые методы предсказания

## 📝 Описание
Изучение Support Vector Regression (SVR) для предсказания цен акций и интеграция с MetaTrader 5 для реальной торговли. SVR - это регрессионная версия SVM, которая может эффективно работать с нелинейными зависимостями в финансовых данных.

## 🎯 Цель
Освоить SVR для создания более точных моделей предсказания цен и построить полноценную торговую систему с интеграцией в MT5.

## 📚 Содержание

### 🧮 Теория Support Vector Regression

#### Основные отличия от SVM классификации
- **SVR предсказывает непрерывные значения**, а не классы
- **ε-трубка (epsilon-tube)**: SVR допускает ошибки в пределах ε-трубки без штрафа
- **Функция потерь**: использует ε-insensitive loss function

#### Математическая формулировка
SVR минимизирует функцию:

```
min 1/2 ||w||² + C Σ(ξᵢ + ξᵢ*)

При ограничениях:
yᵢ - w·φ(xᵢ) - b ≤ ε + ξᵢ
w·φ(xᵢ) + b - yᵢ ≤ ε + ξᵢ*
ξᵢ, ξᵢ* ≥ 0
```

Где:
- `ε` - параметр трубки (epsilon)
- `C` - параметр регуляризации
- `ξᵢ, ξᵢ*` - переменные слабины

### 🔧 Практическая реализация SVR

```python
import pandas as pd
import numpy as np
from sklearn.svm import SVR
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import matplotlib.pyplot as plt
import seaborn as sns

# Подготовка данных для SVR
def prepare_svr_data(df, target_days=1, look_back=20):
    """
    Подготовка данных для SVR с использованием скользящего окна
    
    Parameters:
    df: DataFrame с техническими индикаторами
    target_days: на сколько дней вперед предсказываем
    look_back: количество предыдущих дней для признаков
    """
    
    # Создание лаговых признаков
    features = []
    targets = []
    
    for i in range(look_back, len(df) - target_days):
        # Признаки - данные за предыдущие look_back дней
        feature_row = []
        for col in ['Close', 'Volume', 'RSI', 'MACD', 'BB_Position']:
            if col in df.columns:
                feature_row.extend(df[col].iloc[i-look_back:i].values)
        
        # Целевая переменная - цена через target_days дней
        target = df['Close'].iloc[i + target_days]
        
        features.append(feature_row)
        targets.append(target)
    
    X = np.array(features)
    y = np.array(targets)
    
    return X, y

# Создание расширенных признаков
def create_advanced_features(df):
    """Создание продвинутых признаков для SVR"""
    
    # Технические индикаторы
    import ta
    
    # Все индикаторы ta
    df_with_ta = ta.add_all_ta_features(
        df, open="Open", high="High", low="Low", 
        close="Close", volume="Volume", fillna=True
    )
    
    # Дополнительные признаки
    df_with_ta['Price_Change'] = df['Close'].pct_change()
    df_with_ta['Volume_Change'] = df['Volume'].pct_change()
    df_with_ta['High_Low_Ratio'] = (df['High'] - df['Low']) / df['Close']
    df_with_ta['Open_Close_Ratio'] = (df['Close'] - df['Open']) / df['Open']
    
    # Лаговые признаки
    for lag in [1, 2, 3, 5, 10]:
        df_with_ta[f'Close_Lag_{lag}'] = df['Close'].shift(lag)
        df_with_ta[f'Returns_Lag_{lag}'] = df['Close'].pct_change().shift(lag)
        df_with_ta[f'Volume_Lag_{lag}'] = df['Volume'].shift(lag)
    
    # Скользящие статистики
    for window in [5, 10, 20]:
        df_with_ta[f'Returns_Mean_{window}'] = df['Close'].pct_change().rolling(window).mean()
        df_with_ta[f'Returns_Std_{window}'] = df['Close'].pct_change().rolling(window).std()
        df_with_ta[f'Volume_Mean_{window}'] = df['Volume'].rolling(window).mean()
    
    return df_with_ta.dropna()

# Подготовка данных
enhanced_data = create_advanced_features(stock_data)
X, y = prepare_svr_data(enhanced_data)

print(f"Размер данных: {X.shape}")
print(f"Количество признаков: {X.shape[1]}")
```

### 🎯 Обучение SVR модели

```python
# Разделение данных (важно сохранить временной порядок)
split_idx = int(0.8 * len(X))
X_train, X_test = X[:split_idx], X[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]

print(f"Обучающая выборка: {X_train.shape}")
print(f"Тестовая выборка: {X_test.shape}")

# Масштабирование данных (критически важно для SVR!)
scaler_X = StandardScaler()
scaler_y = StandardScaler()

X_train_scaled = scaler_X.fit_transform(X_train)
X_test_scaled = scaler_X.transform(X_test)

y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()
y_test_scaled = scaler_y.transform(y_test.reshape(-1, 1)).flatten()

# Обучение базовой SVR модели
svr_model = SVR(kernel='rbf', C=100, gamma='scale', epsilon=0.01)
svr_model.fit(X_train_scaled, y_train_scaled)

# Предсказания
y_train_pred_scaled = svr_model.predict(X_train_scaled)
y_test_pred_scaled = svr_model.predict(X_test_scaled)

# Обратное масштабирование
y_train_pred = scaler_y.inverse_transform(y_train_pred_scaled.reshape(-1, 1)).flatten()
y_test_pred = scaler_y.inverse_transform(y_test_pred_scaled.reshape(-1, 1)).flatten()

# Метрики качества
train_mse = mean_squared_error(y_train, y_train_pred)
test_mse = mean_squared_error(y_test, y_test_pred)
train_r2 = r2_score(y_train, y_train_pred)
test_r2 = r2_score(y_test, y_test_pred)

print(f"=== РЕЗУЛЬТАТЫ SVR ===")
print(f"Train MSE: {train_mse:.6f}, R²: {train_r2:.4f}")
print(f"Test MSE: {test_mse:.6f}, R²: {test_r2:.4f}")
print(f"Train RMSE: {np.sqrt(train_mse):.4f}")
print(f"Test RMSE: {np.sqrt(test_mse):.4f}")
```

### ⚙️ Оптимизация гиперпараметров SVR

```python
def optimize_svr_parameters(X_train, y_train, cv=5):
    """Оптимизация гиперпараметров SVR"""
    
    # Параметры для поиска
    param_grid = {
        'kernel': ['rbf', 'poly', 'sigmoid'],
        'C': [0.1, 1, 10, 100, 1000],
        'gamma': ['scale', 'auto', 0.001, 0.01, 0.1, 1],
        'epsilon': [0.001, 0.01, 0.1, 0.2]
    }
    
    # Поиск по сетке
    svr = SVR()
    grid_search = GridSearchCV(
        svr, param_grid, cv=cv, 
        scoring='neg_mean_squared_error',
        n_jobs=-1, verbose=1
    )
    
    print("Запуск оптимизации гиперпараметров...")
    grid_search.fit(X_train, y_train)
    
    print(f"Лучшие параметры: {grid_search.best_params_}")
    print(f"Лучший MSE: {-grid_search.best_score_:.6f}")
    
    return grid_search.best_estimator_

# Оптимизация (может занять время)
# best_svr = optimize_svr_parameters(X_train_scaled, y_train_scaled)

# Для демонстрации используем предварительно настроенные параметры
best_svr = SVR(kernel='rbf', C=100, gamma=0.1, epsilon=0.01)
best_svr.fit(X_train_scaled, y_train_scaled)

# Оценка оптимизированной модели
y_pred_optimized_scaled = best_svr.predict(X_test_scaled)
y_pred_optimized = scaler_y.inverse_transform(y_pred_optimized_scaled.reshape(-1, 1)).flatten()

test_mse_optimized = mean_squared_error(y_test, y_pred_optimized)
test_r2_optimized = r2_score(y_test, y_pred_optimized)

print(f"Оптимизированная модель - MSE: {test_mse_optimized:.6f}, R²: {test_r2_optimized:.4f}")
```

### 📊 Сравнение различных моделей регрессии

```python
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor

def compare_regression_models(X_train, X_test, y_train, y_test):
    """Сравнение различных моделей регрессии"""
    
    models = {
        'Linear Regression': LinearRegression(),
        'Ridge Regression': Ridge(alpha=1.0),
        'Lasso Regression': Lasso(alpha=0.1),
        'SVR (RBF)': SVR(kernel='rbf', C=100, gamma='scale'),
        'SVR (Linear)': SVR(kernel='linear', C=1.0),
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
        'MLP Regressor': MLPRegressor(hidden_layer_sizes=(100, 50), random_state=42, max_iter=500)
    }
    
    results = {}
    
    for name, model in models.items():
        print(f"Обучение {name}...")
        
        # Обучение
        model.fit(X_train, y_train)
        
        # Предсказания
        y_pred = model.predict(X_test)
        
        # Метрики
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        
        results[name] = {
            'MSE': mse,
            'RMSE': np.sqrt(mse),
            'R²': r2,
            'MAE': mae
        }
    
    # Результаты
    results_df = pd.DataFrame(results).T
    results_df = results_df.sort_values('R²', ascending=False)
    
    print("\n=== СРАВНЕНИЕ МОДЕЛЕЙ ===")
    print(results_df)
    
    return results_df

# Сравнение моделей
model_comparison = compare_regression_models(
    X_train_scaled, X_test_scaled, 
    y_train_scaled, y_test_scaled
)
```

### 🤖 Интеграция SVR с MetaTrader 5

```python
import MetaTrader5 as mt5
from datetime import datetime, timedelta
import time

class SVRTradingStrategy:
    """Торговая стратегия на основе SVR"""
    
    def __init__(self, svr_model, scaler_X, scaler_y, symbol, lot_size=0.01):
        self.model = svr_model
        self.scaler_X = scaler_X
        self.scaler_y = scaler_y
        self.symbol = symbol
        self.lot_size = lot_size
        self.look_back = 20
        
        # Инициализация MT5
        if not mt5.initialize():
            raise Exception("Не удалось инициализировать MT5")
    
    def get_current_data(self, n_bars=100):
        """Получение текущих данных из MT5"""
        rates = mt5.copy_rates_from_pos(self.symbol, mt5.TIMEFRAME_H1, 0, n_bars)
        
        if rates is None:
            return None
        
        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        df = df.set_index('time')
        df.columns = ['Open', 'High', 'Low', 'Close', 'Volume', 'Spread', 'Real_Volume']
        
        return df
    
    def prepare_features(self, df):
        """Подготовка признаков для модели"""
        # Создание технических индикаторов
        enhanced_df = create_advanced_features(df)
        
        # Извлечение последних признаков
        if len(enhanced_df) < self.look_back:
            return None
        
        # Создание признаков как в обучении
        feature_row = []
        for col in ['Close', 'Volume', 'RSI', 'MACD', 'BB_Position']:
            if col in enhanced_df.columns:
                feature_row.extend(enhanced_df[col].iloc[-self.look_back:].values)
        
        return np.array(feature_row).reshape(1, -1)
    
    def predict_price(self):
        """Предсказание цены"""
        # Получение данных
        current_data = self.get_current_data()
        if current_data is None:
            return None
        
        # Подготовка признаков
        features = self.prepare_features(current_data)
        if features is None:
            return None
        
        try:
            # Масштабирование
            features_scaled = self.scaler_X.transform(features)
            
            # Предсказание
            prediction_scaled = self.model.predict(features_scaled)
            prediction = self.scaler_y.inverse_transform(
                prediction_scaled.reshape(-1, 1)
            )[0][0]
            
            current_price = current_data['Close'].iloc[-1]
            expected_change = (prediction - current_price) / current_price
            
            return {
                'current_price': current_price,
                'predicted_price': prediction,
                'expected_change': expected_change,
                'prediction_time': datetime.now()
            }
            
        except Exception as e:
            print(f"Ошибка предсказания: {e}")
            return None
    
    def generate_signal(self, threshold=0.005):
        """Генерация торгового сигнала"""
        prediction = self.predict_price()
        
        if prediction is None:
            return 0, prediction
        
        expected_change = prediction['expected_change']
        
        if expected_change > threshold:
            return 1, prediction  # Покупка
        elif expected_change < -threshold:
            return -1, prediction  # Продажа
        else:
            return 0, prediction  # Удержание
    
    def execute_trade(self, signal):
        """Исполнение торговых сигналов"""
        if signal == 0:
            return None
        
        # Получение текущих позиций
        positions = mt5.positions_get(symbol=self.symbol)
        
        # Закрытие противоположных позиций
        for pos in positions:
            if (signal == 1 and pos.type == mt5.POSITION_TYPE_SELL) or \
               (signal == -1 and pos.type == mt5.POSITION_TYPE_BUY):
                self.close_position(pos.ticket)
        
        # Открытие новой позиции если нет текущих
        current_positions = mt5.positions_get(symbol=self.symbol)
        if len(current_positions) == 0:
            if signal == 1:
                return self.place_buy_order()
            elif signal == -1:
                return self.place_sell_order()
        
        return None
    
    def place_buy_order(self):
        """Размещение ордера на покупку"""
        price = mt5.symbol_info_tick(self.symbol).ask
        sl = price * 0.99  # 1% стоп-лосс
        tp = price * 1.02  # 2% тейк-профит
        
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": self.symbol,
            "volume": self.lot_size,
            "type": mt5.ORDER_TYPE_BUY,
            "price": price,
            "sl": sl,
            "tp": tp,
            "deviation": 20,
            "magic": 234000,
            "comment": "SVR BUY",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        
        result = mt5.order_send(request)
        return result
    
    def place_sell_order(self):
        """Размещение ордера на продажу"""
        price = mt5.symbol_info_tick(self.symbol).bid
        sl = price * 1.01  # 1% стоп-лосс
        tp = price * 0.98  # 2% тейк-профит
        
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": self.symbol,
            "volume": self.lot_size,
            "type": mt5.ORDER_TYPE_SELL,
            "price": price,
            "sl": sl,
            "tp": tp,
            "deviation": 20,
            "magic": 234000,
            "comment": "SVR SELL",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        
        result = mt5.order_send(request)
        return result
    
    def close_position(self, ticket):
        """Закрытие позиции"""
        positions = mt5.positions_get(ticket=ticket)
        if not positions:
            return None
        
        position = positions[0]
        
        if position.type == mt5.POSITION_TYPE_BUY:
            order_type = mt5.ORDER_TYPE_SELL
            price = mt5.symbol_info_tick(self.symbol).bid
        else:
            order_type = mt5.ORDER_TYPE_BUY
            price = mt5.symbol_info_tick(self.symbol).ask
        
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": self.symbol,
            "volume": position.volume,
            "type": order_type,
            "position": ticket,
            "price": price,
            "deviation": 20,
            "magic": 234000,
            "comment": "SVR Close",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        
        result = mt5.order_send(request)
        return result
    
    def run_strategy(self, duration_minutes=60):
        """Запуск стратегии на определенное время"""
        start_time = datetime.now()
        end_time = start_time + timedelta(minutes=duration_minutes)
        
        print(f"Запуск SVR стратегии для {self.symbol}")
        print(f"Время работы: {duration_minutes} минут")
        
        while datetime.now() < end_time:
            try:
                # Генерация сигнала
                signal, prediction = self.generate_signal(threshold=0.003)
                
                if prediction:
                    current_price = prediction['current_price']
                    predicted_price = prediction['predicted_price']
                    expected_change = prediction['expected_change']
                    
                    print(f"{datetime.now().strftime('%H:%M:%S')} | "
                          f"Текущая цена: {current_price:.5f} | "
                          f"Прогноз: {predicted_price:.5f} | "
                          f"Изменение: {expected_change:.3%} | "
                          f"Сигнал: {signal}")
                    
                    # Исполнение сигнала
                    if signal != 0:
                        result = self.execute_trade(signal)
                        if result and result.retcode == mt5.TRADE_RETCODE_DONE:
                            action = "ПОКУПКА" if signal == 1 else "ПРОДАЖА"
                            print(f"  ✓ Исполнен ордер: {action}")
                
                # Пауза между проверками
                time.sleep(60)  # Проверяем каждую минуту
                
            except Exception as e:
                print(f"Ошибка в стратегии: {e}")
                time.sleep(30)
        
        print("Стратегия завершена")

# Создание и запуск SVR стратегии
# svr_strategy = SVRTradingStrategy(best_svr, scaler_X, scaler_y, "EURUSD", 0.01)

# Тестовый запуск (раскомментируйте для реального использования)
# svr_strategy.run_strategy(duration_minutes=30)
```

### 📈 Визуализация результатов

```python
def plot_svr_results(y_test, y_pred, dates=None):
    """Визуализация результатов SVR"""
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # График 1: Сравнение фактических и предсказанных значений
    axes[0, 0].plot(y_test, label='Фактические', alpha=0.7)
    axes[0, 0].plot(y_pred, label='Предсказанные', alpha=0.7)
    axes[0, 0].set_title('Фактические vs Предсказанные цены')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # График 2: Scatter plot
    axes[0, 1].scatter(y_test, y_pred, alpha=0.6)
    axes[0, 1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    axes[0, 1].set_xlabel('Фактические цены')
    axes[0, 1].set_ylabel('Предсказанные цены')
    axes[0, 1].set_title('Корреляция фактических и предсказанных цен')
    axes[0, 1].grid(True, alpha=0.3)
    
    # График 3: Ошибки предсказания
    errors = y_test - y_pred
    axes[1, 0].plot(errors, color='red', alpha=0.7)
    axes[1, 0].axhline(y=0, color='black', linestyle='--', alpha=0.5)
    axes[1, 0].set_title('Ошибки предсказания')
    axes[1, 0].set_ylabel('Ошибка')
    axes[1, 0].grid(True, alpha=0.3)
    
    # График 4: Распределение ошибок
    axes[1, 1].hist(errors, bins=30, alpha=0.7, density=True)
    axes[1, 1].axvline(x=0, color='red', linestyle='--', alpha=0.5)
    axes[1, 1].set_title('Распределение ошибок')
    axes[1, 1].set_xlabel('Ошибка')
    axes[1, 1].set_ylabel('Плотность')
    axes[1, 1].grid(True, alpha=0.3)
    
    # Добавляем метрики на график
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    
    fig.suptitle(f'SVR Results - MSE: {mse:.6f}, R²: {r2:.4f}, MAE: {mae:.6f}', 
                 fontsize=16)
    
    plt.tight_layout()
    plt.show()

# Визуализация результатов
plot_svr_results(y_test, y_pred_optimized)
```

## 📋 Требования
```bash
pip install scikit-learn pandas numpy matplotlib seaborn ta MetaTrader5
```

## 🔗 Связанные файлы
- `Chapter_08_SVR.ipynb` - основной файл с примерами SVR
- `Chapter_08_MT5.py` - модуль для работы с MetaTrader 5

## 🎯 Ключевые преимущества SVR
1. **Нелинейность**: эффективно работает с нелинейными зависимостями
2. **Робастность**: устойчив к выбросам благодаря ε-трубке
3. **Гибкость**: различные ядра для разных типов данных
4. **Регуляризация**: встроенная защита от переобучения
5. **Точность**: часто превосходит линейные модели на финансовых данных

## ⚠️ Важные ограничения
1. **Вычислительная сложность**: медленное обучение на больших данных
2. **Подбор параметров**: требует тщательной настройки гиперпараметров
3. **Масштабирование обязательно**: чувствительность к масштабу признаков
4. **Интерпретируемость**: сложность в понимании логики решений
5. **Память**: высокие требования к памяти для больших датасетов

## 💡 Лучшие практики
- Всегда масштабируйте данные перед обучением SVR
- Используйте кросс-валидацию для выбора параметров
- Экспериментируйте с различными ядрами
- Создавайте информативные признаки (feature engineering)
- Комбинируйте SVR с другими алгоритмами в ансамблях
- Регулярно переобучайте модель на свежих данных
- Тестируйте стратегии на демо-счете перед реальной торговлей
