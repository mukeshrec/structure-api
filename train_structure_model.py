import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

# -----------------------------
# Load dataset
# -----------------------------
df = pd.read_csv("structure_converted.csv")

print("Dataset:", df.head())

# -----------------------------
# Prepare data
# -----------------------------

# Remove soil_type if present
if "soil type" in df.columns:
    df = df.drop(columns=["soil type"])

X = df[["feasibility", "latitude", "longitude", "roof area", "open space"]]
y = df["structure recommendation"]

# categorical + numeric
categorical = ["feasibility"]
numeric = ["latitude", "longitude", "roof area", "open space"]

preprocess = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ("num", "passthrough", numeric),
    ]
)

# -----------------------------
# Train model
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

clf = Pipeline(
    steps=[
        ("prep", preprocess),
        ("model", RandomForestClassifier(n_estimators=200, random_state=42)),
    ]
)

clf.fit(X_train, y_train)

pred = clf.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, pred))
print("\nReport:\n", classification_report(y_test, pred))

joblib.dump(clf, "structure_model.pkl")
print("Model saved as structure_model.pkl")
