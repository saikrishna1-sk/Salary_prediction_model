import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import pickle
import os

# --------- CONFIG ---------
CSV_PATH = r'C:\Users\PRASUNA\Downloads\adult 3.csv'  # change if needed
MODEL_OUTPUT = 'salary_model.pkl'
# --------------------------

# Load dataset
if not os.path.exists(CSV_PATH):
    raise FileNotFoundError(f"CSV not found at: {CSV_PATH}. Put your dataset there or change CSV_PATH.")

data = pd.read_csv(CSV_PATH)

# Basic cleaning
data = data.replace('?', np.nan).dropna()

# Normalize column names
data.columns = [c.strip() for c in data.columns]

# Required feature list
selected_features = ['age', 'education', 'occupation', 'hours-per-week', 'gender']
for col in selected_features:
    if col not in data.columns:
        raise KeyError(f"Required column '{col}' not found in CSV. Columns found: {list(data.columns)}")

# Create numeric salary if not present
if 'salary' in data.columns:
    try:
        data['salary'] = pd.to_numeric(data['salary'], errors='raise').astype(int)
        print("Using existing numeric 'salary' column from CSV.")
    except Exception:
        raise ValueError("Column 'salary' exists but is not numeric. Convert to integers or remove it.")
else:
    print("No 'salary' column found. Creating deterministic synthetic integer salary.")
    # Education adjustment map
    edu_map = {
        'Preschool': -7000, '1st-4th': -6000, '5th-6th': -5000, '7th-8th': -4000,
        '9th': -3000, '10th': -2000, '11th': -1000, '12th': 0,
        'HS-grad': 2000, 'Some-college': 4000, 'Bachelors': 8000, 'Masters': 12000,
        'Prof-school': 15000, 'Doctorate': 20000
    }

    def deterministic_salary(row):
        inc = str(row.get('income', '')).strip()
        base = 70000 if inc == '>50K' else 40000
        edu_adj = edu_map.get(str(row.get('education', '')).strip(), 0)
        hrs = float(row.get('hours-per-week', 40))
        hrs_adj = (hrs - 40) * 400.0
        age = float(row.get('age', 30))
        age_adj = max(0.0, (age - 25.0)) * 150.0
        occ = str(row.get('occupation', '')).strip()
        occ_hash = abs(hash(occ)) % 12001
        occ_adj = occ_hash - 6000
        gender = str(row.get('gender', '')).strip().lower()
        gender_adj = 500 if gender in ['male', 'm'] else 0
        salary = base + edu_adj + hrs_adj + age_adj + occ_adj + gender_adj
        return int(max(1000, round(salary)))

    data['salary'] = data.apply(deterministic_salary, axis=1)

# Build features and target
X = data[selected_features].copy()
y = data['salary'].astype(int)

# Identify numeric and categorical columns
num_cols = ['age', 'hours-per-week']
cat_cols = ['education', 'occupation', 'gender']

# Preprocessing
numeric_transformer = SimpleImputer(strategy='median')
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

preprocessor = ColumnTransformer(transformers=[
    ('num', numeric_transformer, num_cols),
    ('cat', categorical_transformer, cat_cols)
], remainder='drop')

# Regressor
model = RandomForestRegressor(
    n_estimators=200,
    max_depth=20,
    min_samples_split=5,
    random_state=42,
    n_jobs=-1
)

pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('model', model)
])

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Fit
pipeline.fit(X_train, y_train)

# Evaluate
y_pred = pipeline.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"✅ Model trained | MSE: {mse:.2f}, R2: {r2:.4f}")

# Save model
pickle.dump(pipeline, open(MODEL_OUTPUT, 'wb'))
print(f"💾 Model saved as {MODEL_OUTPUT}")