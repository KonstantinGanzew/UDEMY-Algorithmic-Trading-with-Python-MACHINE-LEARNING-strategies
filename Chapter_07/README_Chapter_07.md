# Глава 7: Машина опорных векторов (SVM) для предсказания цен акций

## 📝 Описание
Изучение алгоритма Support Vector Machine (SVM) для предсказания направления движения цен акций и создания торговых стратегий на основе классификации.

## 🎯 Цель
Понять принципы работы SVM, научиться применять его для классификации финансовых данных и создавать торговые стратегии на основе предсказаний.

## 📚 Содержание

### 🧮 Теория SVM

#### Основные концепции
**Support Vector Machine** - это алгоритм машинного обучения, который находит оптимальную разделяющую гиперплоскость между классами данных.

**Ключевые идеи:**
- **Максимизация отступа**: SVM ищет границу решения, которая максимально далека от ближайших точек каждого класса
- **Опорные векторы**: точки, лежащие на границе отступа и определяющие положение разделяющей гиперплоскости
- **Ядерный трюк**: позволяет работать с нелинейными данными, проецируя их в пространство более высокой размерности

#### Математическая формулировка
Для линейного SVM оптимизационная задача:

```
Минимизировать: 1/2 ||w||² + C Σ ξᵢ

При ограничениях:
yᵢ(w·xᵢ + b) ≥ 1 - ξᵢ
ξᵢ ≥ 0
```

Где:
- `w` - вектор весов
- `C` - параметр регуляризации
- `ξᵢ` - переменные слабины (slack variables)
- `yᵢ` - метки классов (-1 или +1)

### 🔧 Практическая реализация

```python
import pandas as pd
import numpy as np
from sklearn.svm import SVC, SVR
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

# Подготовка данных для классификации
def prepare_svm_classification_data(df, prediction_days=1, threshold=0.01):
    """
    Подготовка данных для SVM классификации
    
    Parameters:
    df: DataFrame с данными и техническими индикаторами
    prediction_days: на сколько дней вперед предсказываем
    threshold: минимальное изменение цены для формирования классов
    """
    
    # Создаем целевую переменную (направление движения цены)
    future_returns = df['Close'].pct_change(prediction_days).shift(-prediction_days)
    
    # Классификация: 1 - рост, 0 - падение, -1 - боковик
    df['Target'] = np.where(future_returns > threshold, 1,
                   np.where(future_returns < -threshold, -1, 0))
    
    # Признаки для модели
    feature_columns = [
        'SMA_10', 'SMA_20', 'SMA_50', 
        'RSI', 'MACD', 'MACD_Signal', 'MACD_Histogram',
        'BB_Upper', 'BB_Lower', 'BB_Position',
        'ATR', 'Volume_SMA', 'Returns_5d',
        'Volatility_20d', 'Price_Position'
    ]
    
    # Очистка данных
    clean_df = df.dropna()
    
    X = clean_df[feature_columns]
    y = clean_df['Target']
    
    return X, y, clean_df

# Подготовка данных
X, y, data = prepare_svm_classification_data(features_data)

# Удаляем нейтральные случаи для бинарной классификации
mask = y != 0
X_binary = X[mask]
y_binary = y[mask]

print(f"Общее количество наблюдений: {len(X)}")
print(f"Для бинарной классификации: {len(X_binary)}")
print(f"Распределение классов: {dict(y_binary.value_counts())}")
```

### 🎯 Обучение SVM модели

```python
# Разделение данных
X_train, X_test, y_train, y_test = train_test_split(
    X_binary, y_binary, test_size=0.3, random_state=42, stratify=y_binary, shuffle=False
)

# Масштабирование признаков (критично для SVM!)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Обучение базовой SVM модели
svm_model = SVC(kernel='rbf', random_state=42)
svm_model.fit(X_train_scaled, y_train)

# Предсказания
y_pred = svm_model.predict(X_test_scaled)
y_pred_proba = svm_model.decision_function(X_test_scaled)

# Оценка модели
accuracy = accuracy_score(y_test, y_pred)
print(f"Точность модели: {accuracy:.4f}")

print("\nОтчет по классификации:")
print(classification_report(y_test, y_pred))

# Матрица ошибок
plt.figure(figsize=(8, 6))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Падение', 'Рост'], 
            yticklabels=['Падение', 'Рост'])
plt.title('Матрица ошибок SVM')
plt.ylabel('Истинные значения')
plt.xlabel('Предсказанные значения')
plt.show()
```

### ⚙️ Оптимизация гиперпараметров

```python
def optimize_svm_hyperparameters(X_train, y_train, cv=5):
    """Оптимизация гиперпараметров SVM"""
    
    # Параметры для поиска
    param_grid = {
        'C': [0.1, 1, 10, 100, 1000],
        'gamma': ['scale', 'auto', 0.001, 0.01, 0.1, 1],
        'kernel': ['rbf', 'poly', 'sigmoid']
    }
    
    # Поиск по сетке
    svm = SVC(random_state=42)
    grid_search = GridSearchCV(
        svm, param_grid, cv=cv, 
        scoring='accuracy', n_jobs=-1, verbose=1
    )
    
    grid_search.fit(X_train, y_train)
    
    print(f"Лучшие параметры: {grid_search.best_params_}")
    print(f"Лучшая точность CV: {grid_search.best_score_:.4f}")
    
    return grid_search.best_estimator_

# Оптимизация
best_svm = optimize_svm_hyperparameters(X_train_scaled, y_train)

# Переобучение с лучшими параметрами
y_pred_optimized = best_svm.predict(X_test_scaled)
accuracy_optimized = accuracy_score(y_test, y_pred_optimized)

print(f"Точность оптимизированной модели: {accuracy_optimized:.4f}")
```

### 📊 Различные ядра SVM

```python
def compare_svm_kernels(X_train, X_test, y_train, y_test):
    """Сравнение различных ядер SVM"""
    
    kernels = ['linear', 'poly', 'rbf', 'sigmoid']
    results = {}
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    axes = axes.flatten()
    
    for i, kernel in enumerate(kernels):
        # Обучение модели
        if kernel == 'poly':
            svm = SVC(kernel=kernel, degree=3, random_state=42)
        else:
            svm = SVC(kernel=kernel, random_state=42)
        
        svm.fit(X_train, y_train)
        
        # Предсказания
        y_pred = svm.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        # Кросс-валидация
        cv_scores = cross_val_score(svm, X_train, y_train, cv=5)
        
        results[kernel] = {
            'accuracy': accuracy,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std()
        }
        
        # Визуализация матрицы ошибок
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i],
                   xticklabels=['Падение', 'Рост'],
                   yticklabels=['Падение', 'Рост'])
        axes[i].set_title(f'{kernel.upper()} Kernel\nAccuracy: {accuracy:.3f}')
        axes[i].set_ylabel('Истинные значения')
        axes[i].set_xlabel('Предсказанные значения')
    
    plt.tight_layout()
    plt.show()
    
    # Сводная таблица
    results_df = pd.DataFrame(results).T
    results_df = results_df.sort_values('accuracy', ascending=False)
    
    print("Сравнение ядер SVM:")
    print(results_df)
    
    return results_df

# Сравнение ядер
kernel_comparison = compare_svm_kernels(X_train_scaled, X_test_scaled, y_train, y_test)
```

### 💹 Создание торговой стратегии на SVM

```python
class SVMTradingStrategy:
    def __init__(self, model, scaler, feature_columns, confidence_threshold=0.5):
        self.model = model
        self.scaler = scaler
        self.feature_columns = feature_columns
        self.confidence_threshold = confidence_threshold
    
    def generate_signals(self, df):
        """Генерация торговых сигналов на основе SVM предсказаний"""
        
        # Подготовка признаков
        X = df[self.feature_columns].fillna(method='ffill')
        X_scaled = self.scaler.transform(X)
        
        # Предсказания и уверенность
        predictions = self.model.predict(X_scaled)
        decision_scores = self.model.decision_function(X_scaled)
        
        # Преобразуем decision scores в вероятности (приблизительно)
        confidence = np.abs(decision_scores)
        
        # Генерация сигналов с учетом уверенности
        signals = np.where(
            (predictions == 1) & (confidence >= self.confidence_threshold), 1,
            np.where(
                (predictions == -1) & (confidence >= self.confidence_threshold), -1, 0
            )
        )
        
        results = pd.DataFrame({
            'Date': df.index,
            'Close': df['Close'],
            'Prediction': predictions,
            'Confidence': confidence,
            'Signal': signals
        })
        
        return results
    
    def backtest_strategy(self, signals_df, initial_capital=10000, transaction_cost=0.001):
        """Бэктестирование SVM стратегии"""
        
        df = signals_df.copy()
        df['Returns'] = df['Close'].pct_change()
        df['Position'] = df['Signal'].shift(1).fillna(0)
        
        # Расчет доходности стратегии
        df['Strategy_Returns'] = df['Returns'] * df['Position']
        
        # Учет транзакционных издержек
        position_changes = df['Position'].diff().fillna(0)
        transaction_costs = np.abs(position_changes) * transaction_cost
        df['Net_Returns'] = df['Strategy_Returns'] - transaction_costs
        
        # Кумулятивная доходность
        df['Cumulative_Returns'] = (1 + df['Net_Returns']).cumprod()
        df['Portfolio_Value'] = initial_capital * df['Cumulative_Returns']
        
        # Buy & Hold
        df['BH_Cumulative'] = (1 + df['Returns']).cumprod()
        df['BH_Value'] = initial_capital * df['BH_Cumulative']
        
        return df

# Создание и тестирование стратегии
strategy = SVMTradingStrategy(best_svm, scaler, X.columns, confidence_threshold=0.3)
signals = strategy.generate_signals(data)
backtest_results = strategy.backtest_strategy(signals)

# Анализ результатов
total_return = (backtest_results['Portfolio_Value'].iloc[-1] - backtest_results['Portfolio_Value'].iloc[0]) / backtest_results['Portfolio_Value'].iloc[0]
buy_hold_return = (backtest_results['BH_Value'].iloc[-1] - backtest_results['BH_Value'].iloc[0]) / backtest_results['BH_Value'].iloc[0]

print(f"Доходность SVM стратегии: {total_return:.2%}")
print(f"Доходность Buy & Hold: {buy_hold_return:.2%}")
print(f"Превышение: {(total_return - buy_hold_return):.2%}")

# Анализ сигналов
signal_counts = signals['Signal'].value_counts()
print(f"\nРаспределение сигналов:")
print(f"Покупка (1): {signal_counts.get(1, 0)}")
print(f"Удержание (0): {signal_counts.get(0, 0)}")
print(f"Продажа (-1): {signal_counts.get(-1, 0)}")
```

### 📊 Анализ важности признаков

```python
def analyze_feature_importance_svm(model, feature_names, X_train, y_train):
    """Анализ важности признаков для SVM"""
    
    # Для RBF SVM используем пермутационную важность
    from sklearn.inspection import permutation_importance
    
    # Пермутационная важность
    perm_importance = permutation_importance(
        model, X_train, y_train, n_repeats=10, random_state=42
    )
    
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': perm_importance.importances_mean,
        'Std': perm_importance.importances_std
    }).sort_values('Importance', ascending=False)
    
    # Визуализация
    plt.figure(figsize=(10, 8))
    plt.barh(range(len(importance_df)), importance_df['Importance'], 
             xerr=importance_df['Std'])
    plt.yticks(range(len(importance_df)), importance_df['Feature'])
    plt.xlabel('Пермутационная важность')
    plt.title('Важность признаков для SVM модели')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.show()
    
    return importance_df.head(10)

# Анализ важности признаков
top_features = analyze_feature_importance_svm(best_svm, X.columns, X_train_scaled, y_train)
print("Топ-10 наиболее важных признаков:")
print(top_features)
```

### 🎛️ SVM для регрессии (SVR)

```python
from sklearn.svm import SVR

def svm_regression_strategy(X, y, test_size=0.3):
    """Стратегия на основе SVM регрессии"""
    
    # Разделение данных
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, shuffle=False
    )
    
    # Масштабирование
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    
    X_train_scaled = scaler_X.fit_transform(X_train)
    X_test_scaled = scaler_X.transform(X_test)
    y_train_scaled = scaler_y.fit_transform(y_train.values.reshape(-1, 1)).flatten()
    
    # Обучение SVR
    svr_model = SVR(kernel='rbf', C=100, gamma='scale')
    svr_model.fit(X_train_scaled, y_train_scaled)
    
    # Предсказания
    y_pred_scaled = svr_model.predict(X_test_scaled)
    y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
    
    # Метрики
    from sklearn.metrics import mean_squared_error, r2_score
    
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"MSE: {mse:.6f}")
    print(f"R²: {r2:.4f}")
    print(f"RMSE: {np.sqrt(mse):.6f}")
    
    return svr_model, scaler_X, scaler_y, y_pred, y_test

# Пример использования SVR для предсказания доходности
y_returns = data['Returns'].shift(-1).dropna()  # Следующий день
X_for_regression = X[:-1]  # Убираем последнюю строку

svr_model, scaler_X, scaler_y, y_pred, y_test = svm_regression_strategy(
    X_for_regression, y_returns
)
```

### 📈 Визуализация результатов

```python
def plot_svm_strategy_results(backtest_results, signals):
    """Визуализация результатов SVM стратегии"""
    
    fig, axes = plt.subplots(3, 1, figsize=(15, 12))
    
    # График 1: Цена и сигналы
    axes[0].plot(backtest_results.index, backtest_results['Close'], 
                label='Цена акции', alpha=0.7)
    
    # Сигналы покупки и продажи
    buy_signals = signals[signals['Signal'] == 1]
    sell_signals = signals[signals['Signal'] == -1]
    
    axes[0].scatter(buy_signals['Date'], buy_signals['Close'], 
                   color='green', marker='^', s=60, label='Покупка', alpha=0.7)
    axes[0].scatter(sell_signals['Date'], sell_signals['Close'], 
                   color='red', marker='v', s=60, label='Продажа', alpha=0.7)
    
    axes[0].set_title('Цена акции и торговые сигналы SVM')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # График 2: Сравнение производительности
    axes[1].plot(backtest_results.index, backtest_results['Portfolio_Value'], 
                label='SVM Стратегия', linewidth=2)
    axes[1].plot(backtest_results.index, backtest_results['BH_Value'], 
                label='Buy & Hold', alpha=0.7)
    axes[1].set_title('Сравнение производительности портфелей')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # График 3: Уверенность модели
    axes[2].plot(signals['Date'], signals['Confidence'], 
                color='purple', alpha=0.7, label='Уверенность SVM')
    axes[2].axhline(y=0.5, color='red', linestyle='--', alpha=0.5, 
                   label='Порог уверенности')
    axes[2].set_title('Уверенность SVM модели в предсказаниях')
    axes[2].set_ylabel('Уверенность')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

# Визуализация
plot_svm_strategy_results(backtest_results, signals)
```

## 📋 Требования
```bash
pip install scikit-learn pandas numpy matplotlib seaborn
```

## 🔗 Связанные файлы
- `Chapter_07_SVM_to_predict_stock_prices.ipynb` - основной файл с примерами

## 📈 Следующий шаг
После изучения этой главы переходите к **Главе 8: MetaTrader 5 и SVR**

## ⚠️ Важные особенности SVM
1. **Масштабирование обязательно**: SVM чувствительна к масштабу признаков
2. **Выбор ядра**: RBF хорошо для нелинейных данных, linear для больших датасетов
3. **Параметр C**: контролирует trade-off между сложностью и ошибкой
4. **Интерпретируемость**: SVM сложнее интерпретировать, чем линейные модели
5. **Вычислительная сложность**: может быть медленной на больших датасетах

## 💡 Лучшие практики
- Используйте кросс-валидацию для выбора гиперпараметров
- Экспериментируйте с различными ядрами
- Создавайте ансамбли из нескольких SVM моделей
- Учитывайте уверенность модели при генерации сигналов
- Регулярно переобучайте модель на свежих данных
