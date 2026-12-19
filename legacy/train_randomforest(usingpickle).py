import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import pickle
import math
import os

def upgrade_features(row_42):
    """Takes the 42 wrist-normalized numbers and adds finger-to-finger measurements."""
    # Rebuild into 21 (x, y) pairs
    pts = [(row_42[i], row_42[i+1]) for i in range(0, 42, 2)]
    extra = list(row_42)

    # 1. THUMB TIP (Point 4) relative to all other joints (Fixes A, S, T, M, N, E, K)
    tx, ty = pts[4]
    for i in [2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 20]:
        dx, dy = pts[i][0] - tx, pts[i][1] - ty
        extra.extend([dx, dy, math.hypot(dx, dy)])

    # 2. ADJACENT FINGERTIPS (Fixes U vs V vs R, W)
    # Compare Index(8)-Middle(12), Middle(12)-Ring(16), Ring(16)-Pinky(20)
    for a, b in [(8, 12), (12, 16), (16, 20), (4, 8), (4, 12), (4, 20)]:
        dx, dy = pts[a][0] - pts[b][0], pts[a][1] - pts[b][1]
        extra.extend([dx, dy, math.hypot(dx, dy)])

    # 3. FINGER CURL: Fingertip to its own base knuckle (Fixes E vs S/A, C vs O)
    for tip, base in [(8, 5), (12, 9), (16, 13), (20, 17)]:
        dx, dy = pts[tip][0] - pts[base][0], pts[tip][1] - pts[base][1]
        extra.append(math.hypot(dx, dy))

    return extra

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # project root (this script lives in legacy/)
data_dir = os.path.join(base_dir, "data")                          # data/ folder
models_dir = os.path.join(base_dir, "models")                      # models/ folder
os.makedirs(models_dir, exist_ok=True)                             # create it if missing
csv_file = os.path.join(data_dir, "asl_data.csv")
model_file = os.path.join(models_dir, "legacy_asl_model.pkl")

# Load dataset
df = pd.read_csv(csv_file, header=None)
raw_X = df.iloc[:, 1:].values
y = df.iloc[:, 0].values

# Upgrade all rows with finger-to-finger features
X = np.array([upgrade_features(row) for row in raw_X])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 200 trees + balanced weights helps distinguish tough lookalikes
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

preds = model.predict(X_test)
print(f"Upgraded Model Accuracy: {accuracy_score(y_test, preds) * 100:.2f}%\n")
print("Accuracy Per Letter:")
print(classification_report(y_test, preds))

with open(model_file, "wb") as f:
    pickle.dump(model, f)
print("Saved upgraded model to legacy_asl_model.pkl!")