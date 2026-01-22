
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestRegressor
import joblib
import os

DATA_PATH = 'model/train.csv'
OUT_DIR = 'model'

df = pd.read_csv(DATA_PATH)

X = df.drop('SalePrice', axis=1)
y = df['SalePrice']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)
model.fit(X_scaled, y)

os.makedirs(OUT_DIR, exist_ok=True)
joblib.dump(model, os.path.join(OUT_DIR, 'house_price_model.pkl'))
joblib.dump(scaler, os.path.join(OUT_DIR, 'scaler.pkl'))
