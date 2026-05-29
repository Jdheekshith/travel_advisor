import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, precision_recall_curve
from sklearn.utils import shuffle, resample
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score
import joblib
import os

# Create a directory for saved models if it doesn't exist
os.makedirs('saved', exist_ok=True)

# Load your dataset
df = pd.read_csv("datasets/health_crisis_with_safety.csv")

#  Remove duplicates
df = df.drop_duplicates()
print(f" Duplicate Rows: {df.duplicated().sum()}")

# Remove potentially leaky or highly correlated features
columns_to_drop = [
    'Unnamed: 0', 
    'safe_or_unsafe',  # Keep only binary target
    'Disease',         # Could be too predictive
    'cluster',         # Could be leaky
    'skin_disease',    # Highly correlated health indicators
    'pressure_problem',
    'low_bp',
    'asthma'
]
df = df.drop(columns=columns_to_drop, errors='ignore')

#  Handle non-numeric columns
for col in df.select_dtypes(include="object").columns:
    try:
        df[col] = pd.to_numeric(df[col])
    except:
        df[col] = df[col].astype(str).fillna("Unknown")
        df[col] = LabelEncoder().fit_transform(df[col])#unique values
        print(f" Encoded: {col}")

# Add random noise to numerical features (1% of std dev)->to not memorize patterns
numerical_cols = df.select_dtypes(include=['float64', 'int64']).columns
numerical_cols = numerical_cols.drop('safe_or_unsafe_binary')
for col in numerical_cols:
    noise = np.random.normal(0, 0.01 * df[col].std(), size=len(df))
    df[col] = df[col] + noise

#  Split features and target
target = "safe_or_unsafe_binary"
X = df.drop(columns=[target])
y = df[target]

#  Class distribution
print("\n Class Distribution:")
print(y.value_counts(normalize=True))

# Handle class imbalance using SMOTE or Random Over-Sampling
# Here, we'll use Random Over-Sampling for simplicity
majority_class = X[y == 0]
minority_class = X[y == 1]

# Upsample the minority class
minority_class_upsampled = resample(minority_class, 
                                    replace=True,     # Sample with replacement
                                    n_samples=len(majority_class),  # Match the majority class
                                    random_state=42)

# Combine the upsampled minority class with the majority class
X_balanced = pd.concat([majority_class, minority_class_upsampled])
y_balanced = pd.concat([y[y == 0], y[y == 1].reindex(minority_class_upsampled.index)])

#  Handle missing values
imputer = SimpleImputer(strategy='median')
X_imputed = imputer.fit_transform(X_balanced)

#  Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_imputed)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_balanced, stratify=y_balanced, test_size=0.2, random_state=42)

#  Train Random Forest with stronger regularization
model = RandomForestClassifier(
    n_estimators=50,      # Fewer trees
    max_depth=5,          # Shallow trees
    min_samples_split=10, # Require more samples to split
    min_samples_leaf=5,   # Require more samples in leaves
    max_features='sqrt',  # Use sqrt(n_features) features
    random_state=42
)
model.fit(X_train, y_train)

#  Evaluate
y_pred = model.predict(X_test)
print("\n Accuracy:", accuracy_score(y_test, y_pred))
print(" Classification Report:")
print(classification_report(y_test, y_pred))

# Plot confusion matrix
plt.figure(figsize=(8, 6))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.show()

#  Cross-Validation
scores = cross_val_score(model, X_scaled, y_balanced, cv=5)
print("\n Cross-validation scores:", scores)
print("Mean CV Accuracy: {:.3f} (+/- {:.3f})".format(scores.mean(), scores.std() * 2))

# Feature importance
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)
print("\n Top 10 Important Features:")
print(feature_importance.head(10))

#  Sanity Check: Shuffle target and retrain
y_shuffled = shuffle(y_balanced, random_state=42)
model_shuffled = RandomForestClassifier(
    n_estimators=50, 
    max_depth=5,
    random_state=42
)
model_shuffled.fit(X_scaled, y_shuffled)
shuffled_acc = model_shuffled.score(X_scaled, y_shuffled)
print("\n Accuracy with Shuffled Labels (should be ~0.5):", shuffled_acc)

#  Precision-Recall Curve for Class 0
precision, recall, _ = precision_recall_curve(y_test, model.predict_proba(X_test)[:, 0])
plt.figure(figsize=(8, 6))
plt.plot(recall, precision, marker='.', label='Class 0')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve for Class 0')
plt.legend()
plt.show()


from sklearn.metrics import roc_curve, roc_auc_score

#  ROC Curve and AUC
y_probs = model.predict_proba(X_test)[:, 1]  # Probability estimates for class 1
fpr, tpr, thresholds = roc_curve(y_test, y_probs)
roc_auc = roc_auc_score(y_test, y_probs)

# Plot ROC Curve
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], linestyle='--', color='gray')  # Diagonal line
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend()
plt.grid(True)
plt.show()

# Save the trained model and preprocessors
print("\n Saving model and preprocessors...")
joblib.dump(model, 'saved/random_forest_model.joblib')
joblib.dump(scaler, 'saved/scaler.joblib')
joblib.dump(imputer, 'saved/imputer.joblib')
joblib.dump(list(X.columns), 'saved/feature_names.joblib')
print(" Model and preprocessors saved in 'saved' directory")

# Create a sample code for loading and using the model
with open('saved/example_usage.py', 'w') as f:
    f.write("""import joblib
import pandas as pd

# Load the saved model and preprocessors
model = joblib.load('saved/random_forest_model.joblib')
scaler = joblib.load('saved/scaler.joblib')
imputer = joblib.load('saved/imputer.joblib')
feature_names = joblib.load('saved/feature_names.joblib')

# Example of how to use the model on new data
def predict_safety(new_data):
    # Ensure the data has the correct features in the correct order
    X = new_data[feature_names]
    
    # Apply the same preprocessing steps
    X_imputed = imputer.transform(X)
    X_scaled = scaler.transform(X_imputed)
    
    # Make predictions
    predictions = model.predict(X_scaled)
    probabilities = model.predict_proba(X_scaled)
    
    return predictions, probabilities
""")

#DV
# Top 10 Feature Importance (Bar Plot)
plt.figure(figsize=(10, 6))
sns.barplot(x='importance', y='feature', data=feature_importance.head(10), palette='viridis')
plt.title('Top 10 Important Features')
plt.xlabel('Importance')
plt.ylabel('Feature')
plt.tight_layout()
plt.show()

# Class Distribution Before and After Balancing
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
sns.countplot(x=y, ax=ax[0])
ax[0].set_title('Original Class Distribution')
sns.countplot(x=y_balanced, ax=ax[1])
ax[1].set_title('Balanced Class Distribution')
plt.tight_layout()
plt.show()

# Class Distribution Before and After SMOTE
from sklearn.tree import plot_tree
plt.figure(figsize=(20, 10))
plot_tree(model.estimators_[0], filled=True, feature_names=list(X.columns), max_depth=3)
plt.title('Sample Decision Tree from Random Forest')
plt.show()


