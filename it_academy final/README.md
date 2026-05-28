# Предиктивная диагностика отказа оборудования

## Описание
Проект по прогнозированию отказа авиационных двигателей за 30 циклов до наступления.

## Датасет
NASA CMAPSS Turbofan Engine Degradation Simulation

## Модели
- Logistic Regression (baseline)
- XGBoost (лучшая модель)
- LSTM

## Результаты лучшей модели (XGBoost)
- Recall: 0.889 (88.9% отказов обнаружено)
- Precision: 0.485
- F1-Score: 0.628
- ROC-AUC: 0.990

## Запуск

### Установка зависимостей
```bash
pip install -r requirements.txt
```

### Запуск сервиса
```bash
uvicorn src.app:app --reload
```

### Тестирование модели
```bash
python src/test_model.py
```

## Автор
[Vladimir_final project IT-academy TUSUR]