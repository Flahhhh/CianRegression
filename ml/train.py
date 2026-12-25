from joblib import dump
import pandas as pd

from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_squared_error, root_mean_squared_error, mean_absolute_percentage_error
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.ensemble import AdaBoostRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.linear_model import LinearRegression

seed = 42
dataset = pd.read_csv("./results_processed.csv", index_col="id")

dataset = dataset.drop_duplicates(subset=['lat', 'lng', 'total_area', 'floor', 'rooms_count'])
print(dataset.head())

cat_cols = ["flat_type", "user_trust_level", "has_garage", "from_developer", "has_3d_tour", "is_premium", "category",
            "material_type", "sale_type", "account_type", "is_complete", "is_apartments",
            "is_first_floor", "is_last_floor"]
num_cols = ["rooms_count", "total_area", "kitchen_area", "floor", "floors_total", "loggias_count", "build_year", "lat", "lng", "photos_count",
            "area_per_room", "floor_ratio", "dist_to_center"]

cat_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("ohe", OneHotEncoder(handle_unknown="ignore"))
])

num_pipeline = Pipeline([
    ("knn", KNNImputer(n_neighbors=5, weights="distance"))
])

preprocessor = ColumnTransformer([
    ("cat", cat_pipeline, cat_cols),
    ("num", num_pipeline, num_cols)
])

feature_cols = cat_cols + num_cols
target_col = "price"
print(dataset.info())

"""
model = CatBoostRegressor(verbose=1, random_state=seed)
pipeline = Pipeline([
    ("preprocessor",preprocessor),
    ("scale", StandardScaler()),
    ("model", model)
])

train_x, test_x, train_y, test_y = train_test_split(dataset[feature_cols], dataset[target_col], test_size=0.2, random_state=seed)
pipeline.fit(train_x, train_y)

test_predicted = pipeline.predict(test_x)
print(pd.DataFrame({"predicted": test_predicted, "target": test_y}))
print("score",pipeline.score(test_x, test_y))
print("root_mean_squared_error",root_mean_squared_error(test_predicted, test_y))
print("mean_absolute_percentage_error",mean_absolute_percentage_error(test_predicted, test_y))
"""

model = CatBoostRegressor(verbose=False, thread_count=-1, early_stopping_rounds=100, random_state=seed)
pipeline = Pipeline([
    ("preprocessor",preprocessor),
    ("scale", StandardScaler()),
    ("model", model)
])
train_x, test_x, train_y, test_y = train_test_split(dataset[feature_cols], dataset[target_col], test_size=0.2, random_state=seed)
cv_strat = KFold(n_splits=5, shuffle=True, random_state=seed)
gs = RandomizedSearchCV(
    pipeline,
    n_iter=200,
    cv=cv_strat,
    scoring="r2",
    param_distributions={
        "model__iterations": [1000, 2000, 5000, 8000],
        "model__depth": [3, 5, 7, 9],
        "model__l2_leaf_reg": [1, 3, 5, 10, 15],
        "model__subsample": [0.75, 0.9, 1.0],
        "model__learning_rate": [0.03, 0.05, 0.07, 0.1, 0.15],
        "model__rsm": [0.7, 0.85, 1.0]
    },
    verbose=2,
    n_jobs=1,
    random_state=seed
)
print(model.get_text_feature_indices())
gs.fit(train_x, train_y)
best_score = gs.best_score_
best_model = gs.best_estimator_
print(best_score)
print(best_model)
print(gs.best_params_)
test_predicted = best_model.predict(test_x)
print(pd.DataFrame({"predicted": test_predicted, "target": test_y}))
print("score",best_model.score(test_x, test_y))
print("root_mean_squared_error",root_mean_squared_error(test_predicted, test_y))
print("mean_absolute_percentage_error",mean_absolute_percentage_error(test_predicted, test_y))

dump(gs, "../models/grid_search.joblib", compress=3)
dump(best_model, "../models/model.joblib", compress=3)