import numpy as np
import pandas as pd

dataset = pd.read_csv("./results.csv")
dataset = dataset.drop_duplicates(subset=["id",])

boolean_cols = ["is_complete", "is_apartments", "from_developer", "has_3d_tour", "is_premium", "has_garage"]
cat_cols = ["flat_type", "user_trust_level", "category", "material_type", "sale_type", "account_type"] + boolean_cols
num_cols = ["rooms_count", "total_area", "kitchen_area", "floor", "floors_total", "loggias_count", "build_year", "lat", "lng", "photos_count", "price_per_sqm", "price"]
cols = cat_cols + num_cols
dataset = dataset[cols]

feature = "price" #"price_per_sqm"

dataset[boolean_cols] = dataset[boolean_cols].astype("boolean")
dataset[boolean_cols] = dataset[boolean_cols].fillna(False)
dataset.loc[dataset["flat_type"] == "studio", "rooms_count"] = \
    dataset.loc[dataset["flat_type"] == "studio", "rooms_count"].fillna(1)
#dataset["rooms_count"] = dataset["rooms_count"].astype("int8")
dataset["material_type"] = dataset["material_type"].fillna("unknown")
dataset["loggias_count"] = dataset["loggias_count"].fillna(0)
dataset["loggias_count"] = dataset["loggias_count"].astype("int8")
print(dataset.info())
for col in cat_cols:
    print(col, dataset[col].isna().sum())#/len(dataset))

dataset["area_per_room"] = dataset["total_area"] / dataset["rooms_count"]
dataset["floor_ratio"] = dataset["floor"] / dataset["floors_total"]

dataset["is_first_floor"] = (dataset["floor"] == 1).astype("int8")
dataset["is_last_floor"] = (dataset["floor"] == dataset["floors_total"]).astype("int8")

center_lat, center_lng = 48.7858, 44.7759
dataset["dist_to_center"] = np.sqrt(
    (dataset["lat"] - center_lat) ** 2 + (dataset["lng"] - center_lng) ** 2
)

print(len(dataset))
print(dataset[dataset["category"] == "flatSale"]["build_year"].isna().sum()/len(dataset[dataset["category"] == "flatSale"]["build_year"]))
print(dataset[dataset["category"] == "flatShareSale"]["build_year"].isna().sum()/len(dataset[dataset["category"] == "flatShareSale"]["build_year"]))
dups = dataset.duplicated(subset=['lat', 'lng', 'total_area', 'floor', 'rooms_count']).sum()
print(f"Возможных дублей: {dups}")

dataset = dataset.drop_duplicates(subset=['lat', 'lng', 'total_area', 'floor', 'rooms_count'])
dataset.to_csv("results_processed.csv", index=True, index_label="id")