import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer

# 1. Load Data
df = pd.read_csv("datasets/health_crisis_with_safety.csv")

# 2. Handle categorical columns first
categorical_columns = ['week_of_outbreak', 'state_ut', 'district', 'Disease']
label_encoders = {}

for col in categorical_columns:
    if col in df.columns:
        label_encoders[col] = LabelEncoder()
        # Only encode non-null values
        non_null_mask = df[col].notna()
        df.loc[non_null_mask, col] = label_encoders[col].fit_transform(df.loc[non_null_mask, col])

# 3. Convert all columns to numeric, where possible
df = df.apply(pd.to_numeric, errors='coerce')

# 4. Drop unnecessary columns and the original target column
columns_to_drop = ['Unnamed: 0', 'safe_or_unsafe']  # Keep safe_or_unsafe_binary as target
df_cleaned = df.drop(columns=columns_to_drop, errors='ignore')

# 5. Impute missing values using SimpleImputer
imputer = SimpleImputer(strategy='median')
df_imputed = pd.DataFrame(
    imputer.fit_transform(df_cleaned),
    columns=df_cleaned.columns
)

# 6. Separate features and target
target_col = 'safe_or_unsafe_binary'
X = df_imputed.drop(columns=[target_col])
y = df_imputed[target_col]

# Feature scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=X.columns)

# 7. Check correlation with target
correlation_with_target = df_imputed.corr()[target_col].sort_values(ascending=False)
print("\n🔍 Correlation of features with target:\n", correlation_with_target)

# 8. Split the data
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=99)

# 9. Train Random Forest
clf_rf = RandomForestClassifier(random_state=42)
clf_rf.fit(X_train, y_train)
rf_preds = clf_rf.predict(X_test)

print("\n📄 Classification Report (Random Forest):")
print(classification_report(y_test, rf_preds))

# 10. Train Logistic Regression
clf_lr = LogisticRegression(max_iter=1000)
clf_lr.fit(X_train, y_train)
lr_preds = clf_lr.predict(X_test)

print("\n📄 Classification Report (Logistic Regression):")
print(classification_report(y_test, lr_preds))

# 11. PCA for visualization
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
pca_df = pd.DataFrame(data=X_pca, columns=['PC1', 'PC2'])
pca_df['target'] = y.values

plt.figure(figsize=(8, 6))
sns.scatterplot(x='PC1', y='PC2', hue='target', data=pca_df, palette="coolwarm", alpha=0.7)
plt.title("PCA of Features Colored by Target Class")
plt.show()

# Print feature importance from Random Forest
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': clf_rf.feature_importances_
}).sort_values('importance', ascending=False)

print("\n🎯 Feature Importance:")
print(feature_importance)
