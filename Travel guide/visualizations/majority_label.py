import pandas as pd
import matplotlib.pyplot as plt

# Load your dataset (make sure the path is correct)
df = pd.read_csv("datasets/health_crisis_with_safety.csv")

# Check the value counts for each class (0 = unsafe, 1 = safe)
class_counts = df['safe_or_unsafe_binary'].value_counts()

# Plot the class distribution
plt.figure(figsize=(6, 4))
class_counts.plot(kind='bar', color=['tomato', 'skyblue'])
plt.title("Class Distribution: Safe vs Unsafe")
plt.xlabel("Travel Safety (0 = Unsafe, 1 = Safe)")
plt.ylabel("Number of Records")
plt.xticks(rotation=0)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()
