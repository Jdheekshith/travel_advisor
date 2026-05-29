import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

# ====================== 1. Load & Preprocess Data ======================
df = pd.read_csv('datasets/health_crisis_with_safety.csv')

# Clean 'week_of_outbreak'
df['week_of_outbreak'] = df['week_of_outbreak'].str.extract('(\d+)').astype(float)

# Fill missing values with mean
df.fillna(df.mean(numeric_only=True), inplace=True)

# Define features & target
feature_columns = ['Temp', 'AQI', 'preci', 'LAI', 'week_of_outbreak',
                   'heat_stroke', 'hypothermia', 'migraine', 'allergies', 'dehydration',
                   'skin_disease', 'sunburn_risk', 'respiratory_infection', 'joint_pain',
                   'stroke_risk', 'vertigo_risk', 'asthma', 'low_bp', 'cardiac_arrest',
                   'back_pain', 'paralysis_risk', 'pressure_problem']
X = df[feature_columns]
y = df['safe_or_unsafe_binary']

# ====================== 2. Feature Scaling ======================
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ====================== 3. Train-Test Split ======================
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# ====================== 4. Check Class Balance + Apply SMOTE ======================
from imblearn.over_sampling import SMOTE
print("Class distribution before SMOTE:", y_train.value_counts())
smote = SMOTE(random_state=42)
X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)
print("Class distribution after SMOTE:", pd.Series(y_train_sm).value_counts())

# ====================== 5. Feature Selection (Optional Visualization) ======================
from sklearn.ensemble import RandomForestClassifier  # ✅ Add this

model_fs = RandomForestClassifier(random_state=42)
model_fs.fit(X_train_sm, y_train_sm)
importances = model_fs.feature_importances_
feature_importance_df = pd.DataFrame({
    'feature': feature_columns,
    'importance': importances
}).sort_values(by='importance', ascending=False)
print("\nTop Features:\n", feature_importance_df.head())

# ====================== 6. Model Training + Cross-Validation ======================
from sklearn.model_selection import cross_val_score
clf = RandomForestClassifier(random_state=42)
cv_scores = cross_val_score(clf, X_train_sm, y_train_sm, cv=5)
print("\nCross-validation scores:", cv_scores)
print("Mean CV score:", np.mean(cv_scores))

# ====================== 7. Hyperparameter Tuning ======================
from sklearn.model_selection import GridSearchCV
param_grid = {
    'n_estimators': [100, 150],
    'max_depth': [None, 10, 20],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2]
}
grid = GridSearchCV(RandomForestClassifier(random_state=42), param_grid, cv=5, n_jobs=-1)
grid.fit(X_train_sm, y_train_sm)
print("\nBest Parameters:", grid.best_params_)

# ====================== 8. Final Training with Best Parameters ======================
best_model = grid.best_estimator_
best_model.fit(X_train_sm, y_train_sm)

# ====================== 9. Evaluation ======================
from sklearn.metrics import classification_report, confusion_matrix
y_pred = best_model.predict(X_test)
print("\nClassification Report:\n", classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# ====================== 10. Feature Importance Plot ======================
importance_final = best_model.feature_importances_
importance_df = pd.DataFrame({'Feature': feature_columns, 'Importance': importance_final})
importance_df = importance_df.sort_values(by='Importance', ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(x='Importance', y='Feature', data=importance_df.head(15), palette='viridis')
plt.title('Top 15 Feature Importances')
plt.tight_layout()
plt.show()
