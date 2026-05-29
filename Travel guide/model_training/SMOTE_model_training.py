import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
import joblib
import re
import warnings
warnings.filterwarnings('ignore')

def extract_week_number(week_str):
    """Extract the numeric week number from strings like '36th week'"""
    if pd.isna(week_str):
        return 0
    match = re.search(r'(\d+)', str(week_str))
    return int(match.group(1)) if match else 0

def create_risk_score(row):
    """Create a risk score based on health conditions and environmental factors"""
    risk_score = 0
    
    # Environmental risks
    if row['Temp'] > 308:  # > 35°C
        risk_score += 2
    if row['AQI'] > 150:
        risk_score += 2
    
    # Health risks - each severe condition adds to the risk score
    health_conditions = [
        'heat_stroke', 'hypothermia', 'respiratory_infection',
        'cardiac_arrest', 'stroke_risk', 'paralysis_risk'
    ]
    
    for condition in health_conditions:
        if condition in row and row[condition] == 1:
            risk_score += 3  # Severe conditions have higher weight
    
    # Additional conditions
    minor_conditions = [
        'migraine', 'allergies', 'dehydration', 'sunburn_risk',
        'joint_pain', 'vertigo_risk', 'low_bp', 'back_pain'
    ]
    
    for condition in minor_conditions:
        if condition in row and row[condition] == 1:
            risk_score += 1
    
    return risk_score

# Load the dataset
print("Loading dataset...")
df = pd.read_csv("datasets/health_crisis_with_safety.csv")

# Remove potentially leaky features
columns_to_drop = [
    'Unnamed: 0', 
    'safe_or_unsafe',  # Keep only binary target
    'Disease',         # Could be too predictive
    'cluster'         # Could be leaky
]
df = df.drop(columns=columns_to_drop, errors='ignore')

# Handle categorical columns and string values
df['week_of_outbreak'] = df['week_of_outbreak'].apply(extract_week_number)

# Handle any remaining categorical columns
categorical_columns = df.select_dtypes(include=['object']).columns
for col in categorical_columns:
    le = LabelEncoder()
    df[col] = df[col].fillna('unknown')
    df[col] = le.fit_transform(df[col])

# Convert all columns to numeric
for col in df.columns:
    if col != 'safe_or_unsafe_binary':
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

# Add risk score feature
df['risk_score'] = df.apply(create_risk_score, axis=1)

# Adjust safety threshold based on risk score
df['safe_or_unsafe_binary'] = (df['risk_score'] <= 3).astype(int)  # More conservative threshold

# Print class distribution before SMOTE
print("\nClass distribution before SMOTE:")
print(df['safe_or_unsafe_binary'].value_counts())

# Split features and target
X = df.drop(['safe_or_unsafe_binary', 'risk_score'], axis=1)
y = df['safe_or_unsafe_binary']

# Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Create pipeline with SMOTE and RandomForest
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('smote', SMOTE(random_state=42, sampling_strategy=0.7)),  # Increased minority class ratio
    ('classifier', RandomForestClassifier(
        n_estimators=200,        # More trees
        max_depth=8,             # Limited depth to prevent overfitting
        min_samples_split=10,    # More samples required to split
        min_samples_leaf=5,      # More samples required in leaves
        max_features='sqrt',     # Use sqrt of features
        class_weight={0: 2, 1: 1},  # Weight unsafe predictions more heavily
        random_state=42
    ))
])

# Train the model
print("\nTraining model...")
pipeline.fit(X_train, y_train)

# Make predictions
y_pred = pipeline.predict(X_test)
y_pred_proba = pipeline.predict_proba(X_test)

# Use a more conservative threshold for safety predictions
safety_threshold = 0.7  # Require higher confidence for safe predictions
y_pred_custom = (y_pred_proba[:, 1] >= safety_threshold).astype(int)

# Print classification report with custom threshold
print("\n📄 Classification Report (Custom Threshold):")
print(classification_report(y_test, y_pred_custom))

# Get feature importances
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': pipeline.named_steps['classifier'].feature_importances_
}).sort_values('importance', ascending=False)

print("\n🔍 Top Feature Importances:")
print(feature_importance)

# Plot feature importance
plt.figure(figsize=(10, 6))
sns.barplot(x='importance', y='feature', data=feature_importance.head(10))
plt.title('Top 10 Most Important Features')
plt.tight_layout()
plt.show()

# Plot confusion matrix
plt.figure(figsize=(8, 6))
cm = confusion_matrix(y_test, y_pred_custom)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.show()

# Save the model and preprocessors
print("\nSaving model and preprocessors...")
joblib.dump(pipeline, 'saved/random_forest_model.joblib')
joblib.dump(list(X.columns), 'saved/feature_names.joblib')
print("✅ Model saved successfully")
