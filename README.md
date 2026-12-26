# Pet-project. CIAN Real Estate Valuation

## Overview
This repository contains an end-to-end machine learning model designed to predict real estate prices in the city of Volgograd, based on data from the CIAN website. The project includes a comprehensive web scraper that filters out duplicate listings, as well as a pipeline for collecting, cleaning, and imputing missing values ​​in the dataset. Additionally, an API has been developed for the trained model.

---
## Model and hyperparameters
* Model: `CatBoost`
* Hyperparams:
    * `subsample`: **1.0**
    * `rsm`: **1.0**
    * `learning_rate`: **0.07**
    * `iterations`: **5000**
    * `depth`: **5**

---
## Metrics
|Metric|Value|
|-|-|
|**R²**|~0.86-0.88|
|**WMAPE**|~12.87%|
|**MAE**|914024 ₽|
|**RMSE**|1535932 ₽|

---
## SHAP
![SHAP value of the most important features](img/shap.png)

---
## Model
The trained CatBoost model with the best hyperparameters was published on Hugging Face.

**Hugging_face**: [Model](https://huggingface.co/FFFLAX/real-estate-catboost-regressor)

---
## Anonymized dataset
The final processed dataset has been published on Hugging Face. To ensure privacy, the `lat` and `lng` fields have been removed; however, based on an analysis of the trained model in `notebooks/models.ipynb`, this should not significantly impact the dataset's informativeness.

**Hugging_face**: [Dataset](https://huggingface.co/datasets/FFFLAX/real-estate-price-dataset)

---
## Dependencies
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
## Project structure
```
CianRegression
├── data/
|   └── data/parser.py         # Code for CIAN parsing
├── ml/
|   ├── ml/preprocessing.py    # Raw data preprocessing script
|   └── ml/train.py            # RandomSearchCV + training script
├── notebooks/
|   ├── notebooks/eda.ipynb    # EDA notepad
|   └── notebooks/models.ipynb # Notepad for analize of model training
└── api/
    ├── api/app.py             # Simple API logic
    └── api/models.py          # Data models for API
```

---
## Get started(Windows)
1. Download the project
```bash
https://github.com/Flahhhh/CianRegression.git
cd CianRegression
```
2. Create venv and install dependencies
```bash
py -m venv venv
venv\Scripts\activate

pip install -r requirements.txt
```
3. Model training and data collection
```bash
py data/parser.py
py ml/preprocessing.py
py ml/train.py
```

4. Deploying an API for model inference
```bash
py api/app.py
```

---
## License
MIT License
