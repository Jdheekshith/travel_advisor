from sklearn.cluster import KMeans
import pandas as pd

df = pd.read_csv("datasets/full_health_crisis_dataset.csv")

crisis_cols = [
    'heat_stroke', 'hypothermia', 'migraine', 'allergies', 'dehydration',
    'skin_disease', 'sunburn_risk', 'respiratory_infection', 'joint_pain',
    'stroke_risk', 'vertigo_risk', 'asthma', 'low_bp', 'cardiac_arrest',
    'back_pain', 'paralysis_risk', 'pressure_problem'
]

X = df[crisis_cols]

kmeans = KMeans(n_clusters=2, random_state=42)
df['cluster'] = kmeans.fit_predict(X)

cluster_risk_avg = df.groupby('cluster')[crisis_cols].mean().sum(axis=1)
safe_cluster = cluster_risk_avg.idxmin() 

#map cluster to label
df['safe_or_unsafe'] = df['cluster'].apply(lambda c: 'safe' if c == safe_cluster else 'unsafe')

df['safe_or_unsafe_binary'] = df['safe_or_unsafe'].map({'safe': 1, 'unsafe': 0})

df.to_csv("datasets/health_crisis_with_safety.csv", index=False)
print("Final dataset with 'safe_or_unsafe' column saved as 'health_crisis_with_safety.csv'")
