import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

# 1. Load dataset
df = pd.read_csv("datasets/health_crisis_with_safety.csv")

# 2. Define crisis/health condition columns
crisis_cols = [
    'heat_stroke', 'hypothermia', 'migraine', 'allergies', 'dehydration',
    'skin_disease', 'sunburn_risk', 'respiratory_infection', 'joint_pain',
    'stroke_risk', 'vertigo_risk', 'asthma', 'low_bp', 'cardiac_arrest',
    'back_pain', 'paralysis_risk', 'pressure_problem'
]

# 3. Define environment/weather-related columns
env_cols = [
    'Temp', 'AQI', 'humidity', 'wind_speed', 'pollen_index',
    'uv_index', 'preci', 'LAI', 'week_of_outbreak'
]

# 4. Combine both into full feature list
all_features = env_cols + crisis_cols

# 5. Define Features (X) and Target (y)
X = df[all_features]
y = df['safe_or_unsafe_binary']  # 1 = Safe, 0 = Unsafe

# 6. Split dataset into training/testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 7. Train Random Forest Classifier
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# 8. Predict on test data
y_pred = model.predict(X_test)

# 9. Evaluate the model
print("📊 Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\n📄 Classification Report:")
print(classification_report(y_test, y_pred))
