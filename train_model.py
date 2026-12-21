import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# 1. Baca dataset
df = pd.read_csv("diabetes.csv")

# 2. Ubah nilai 0 yang tidak wajar jadi NaN (sesuai EDA)
kolom_nol = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
df[kolom_nol] = df[kolom_nol].replace(0, np.nan)

# 3. Pisahkan fitur dan target
X = df.drop(columns=["Outcome"])
y = df["Outcome"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# 4. Pipeline + model
# 4. Pipeline + model
pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", DecisionTreeClassifier(
        max_depth=3,
        min_samples_leaf=1,
        class_weight="balanced",
        random_state=42,
    )),
])

# 5. Latih & simpan ulang .pkl versi laptop
pipe.fit(X_train, y_train)
joblib.dump(pipe, "model_terbaik.pkl")

print("DONE! model_terbaik.pkl baru berhasil dibuat.")