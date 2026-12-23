import pandas as pd

from features import prepare_features

data = pd.DataFrame({
    "wage": [5.10, 12.50, 7.80, 20.00, 9.40, 6.30, 15.20, 8.00],
    "education": [10, 16, 12, 18, 12, 11, 16, 13],
    "age": [25, 41, 33, 52, 29, 38, 45, 27],
    "gender": ["female", "male", "female", "male", "male", "female", "female", "male"],
    "union": ["no", "yes", "no", "no", "yes", "no", "no", "yes"],
    "occupation": ["worker", "management", "office", "management", "worker", "services", "technical", "worker"],
})

df = prepare_features(data)

cat_cols = df.select_dtypes(include=["object", "category", "string"]).columns.tolist()
missing_count = int(df.isna().sum().sum())

print("Кестенің өлшемі:", df.shape)
print("Мәтіндік/категориялық бағандар саны:", len(cat_cols))
print("Бос мәндер (NaN) саны:", missing_count)
