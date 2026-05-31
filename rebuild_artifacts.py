import pandas as pd
import numpy as np
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# ── 1. Load data (same steps as the notebook) ─────────────────────────────────
CSV_NAME = "Telecom Customer Churn Dataset.csv"   # change if your file is named differently

df = pd.read_csv(CSV_NAME)

# Clean TotalCharges
df['TotalCharges'] = df['TotalCharges'].replace(" ", None)
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'])
df['TotalCharges'] = df['TotalCharges'].fillna(0)

# ── 2. Feature engineering ────────────────────────────────────────────────────
df['NumServices'] = (
    (df['OnlineSecurity']   == 'Yes').astype(int) +
    (df['OnlineBackup']     == 'Yes').astype(int) +
    (df['DeviceProtection'] == 'Yes').astype(int) +
    (df['TechSupport']      == 'Yes').astype(int) +
    (df['StreamingTV']      == 'Yes').astype(int) +
    (df['StreamingMovies']  == 'Yes').astype(int)
)

df['IsNewCustomer']      = (df['tenure'] < 12).astype(int)
median_charge            = df['MonthlyCharges'].median()
df['HighMonthlyCharges'] = (df['MonthlyCharges'] > median_charge).astype(int)
df['HasFiberOptic']      = (df['InternetService'] == 'Fiber optic').astype(int)
df['LongTermContract']   = df['Contract'].isin(['One year', 'Two year']).astype(int)
df['AutoPayment']        = df['PaymentMethod'].isin([
    'Bank transfer (automatic)', 'Credit card (automatic)'
]).astype(int)

# ── 3. Target ─────────────────────────────────────────────────────────────────
X = df.drop(columns=['customerID', 'Churn'])
y = df['Churn'].map({'Yes': 1, 'No': 0})

# ── 4. Column lists (exactly as in the notebook) ──────────────────────────────
num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges', 'NumServices']

cat_cols = [
    'gender', 'SeniorCitizen', 'Partner', 'Dependents', 'PhoneService',
    'MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup',
    'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies',
    'Contract', 'PaperlessBilling', 'PaymentMethod',
    'IsNewCustomer', 'HighMonthlyCharges', 'HasFiberOptic',
    'LongTermContract', 'AutoPayment',
]

# ── 5. KEY FIX: cast all cat_cols to str BEFORE fitting ───────────────────────
# This ensures the OHE stores its categories as object/str arrays,
# which sklearn's isnan check handles correctly.
X[cat_cols] = X[cat_cols].astype(str)
X[num_cols] = X[num_cols].astype(float)

# ── 6. Split ──────────────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ── 7. Fit preprocessor ───────────────────────────────────────────────────────
preprocessor = ColumnTransformer(transformers=[
    ('num', StandardScaler(),            num_cols),
    ('cat', OneHotEncoder(drop='first'), cat_cols),
])

X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed  = preprocessor.transform(X_test)

# ── 8. Re-train RandomForest (same params as notebook) ────────────────────────
rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    random_state=42,
)
rf_model.fit(X_train_processed, y_train)

from sklearn.metrics import accuracy_score, roc_auc_score
y_pred = rf_model.predict(X_test_processed)
y_prob = rf_model.predict_proba(X_test_processed)[:, 1]
print(f"Accuracy : {accuracy_score(y_test, y_pred):.4f}")
print(f"ROC-AUC  : {roc_auc_score(y_test, y_prob):.4f}")

# ── 9. Save ───────────────────────────────────────────────────────────────────
joblib.dump(preprocessor, 'preprocessor.pkl')
joblib.dump(rf_model,     'random_forest_churn_model.pkl')
print("\nSaved: preprocessor.pkl  &  random_forest_churn_model.pkl")
