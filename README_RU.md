# Pet-проект. Оценка стоимсоти недвижимости ЦИАН

## Обзор
Данный репозиторий содержит реализацию end-to-end ML-модели для решения задачи регрессии для оценки стоимости недвижимости на сайте ЦИАН в городе Волгоград. В рамках проекта реализован полноценный парсер с отсеиванием повторяющихся объявлений, был собран, очищен и дозаполнен датасет. Также для обученной модели был разработан API.

---
## Модель и гиперпараметры
* Модель: `CatBoost`
* Гиперпараметры:
    * `subsample`: **1.0**
    * `rsm`: **1.0**
    * `learning_rate`: **0.07**
    * `iterations`: **5000**
    * `depth`: **5**

---
## Метрики
|Метрика|Значение|
|-|-|
|**R²**|~0.86-0.88|
|**WMAPE**|~12.87%|
|**MAE**|914024 ₽|
|**RMSE**|1535932 ₽|

---
## SHAP
![SHAP самых важных признаков](img/shap.png)

---
## Модель
Обученная модель CatBoost с лучшими гиперпараметрами была опубликована на hugging_face.

**Hugging_face**: [Model](https://huggingface.co/FFFLAX/real-estate-catboost-regressor)

---
## Анонимизированный датасет
Итоговый обработанный датасет опубликован на hugging_face. В целях соблюдения конфиденциальности из него были удалены поля: `lat` и `lng`, но это не должно значительно сказаться на информативности датасета согласно анализу обученной модели в `notebooks/models.ipynb`.

**Hugging_face**: [Dataset](https://huggingface.co/datasets/FFFLAX/real-estate-price-dataset)

---
## Зависимости
* curl_cffi==0.17.1
* beautifulsoup4==4.15.0
* pandas==3.1.2
* scikit-learn<=1.10.0
* catboost==1.2.10
* shap==0.54.1
* fast_api==0.168.4
* pydantic==2.14.4
* uvicorn==0.58.0

---
## Структура проекта
```
CianRegression
├── data/
|   └── data/parser.py         # Код парсинга ЦИАН
├── ml/
|   ├── ml/preprocessing.py    # Скрипт предобработки сырых данных
|   └── ml/train.py            # Скрипт обучения и выбора лучших параметров
├── notebooks/
|   ├── notebooks/eda.ipynb    # Блокнот с разведочным анализом данных
|   └── notebooks/models.ipynb # Блокнот с анализом обучения модели на данных
└── api/
    ├── api/app.py             # Простая логика работы api
    └── api/models.py          # Модели данных для api
```
---
## Как запустить(Windows)
1. Скачать проект
```bash
https://github.com/Flahhhh/CianRegression.git
cd CianRegression
```
2. Создать виртуальную среду и установить зависимости
```bash
py -m venv venv
venv\Scripts\activate

pip install -r requirements.txt
```
3. Обучение модели и сбор данных
```bash
py data/parser.py
py ml/preprocessing.py
py ml/train.py
```

4. Развёртывание api для инференса модели
```bash
py api/app.py
```

---
## Лицензия
MIT License