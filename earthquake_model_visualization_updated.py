import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from sklearn.tree import plot_tree

# === 1. Load Data ===
df_transformed = pd.read_excel("earthquakes_transformed.xlsx")

# === 2. Feature and Target Separation ===
X = df_transformed.drop(columns=['ML'])
y = df_transformed['ML']

# === 3. Scaling ===
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# === 4. Train/Test Split ===
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# === 5. Model Training ===
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# === 6. Prediction and Performance ===
y_pred = model.predict(X_test)

# === 7. Regression Metrics ===
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"Mean Squared Error: {mse:.4f}")
print(f"R^2 Score: {r2:.4f}")

# === 8. Classification Conversion and Confusion Matrix ===
y_test_class = y_test.round().astype(int)
y_pred_class = np.round(y_pred).astype(int)

# Confusion Matrix Calculation
cm = confusion_matrix(y_test_class, y_pred_class)
accuracy = accuracy_score(y_test_class, y_pred_class)
precision = precision_score(y_test_class, y_pred_class, average='weighted', zero_division=0)
recall = recall_score(y_test_class, y_pred_class, average='weighted')
f1 = f1_score(y_test_class, y_pred_class, average='weighted')
print(f"Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1 Score: {f1:.4f}")

# Visualization: Confusion Matrix
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=np.unique(y_test_class),
            yticklabels=np.unique(y_test_class))
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.show()

# === 9. General Regression Visualization ===

# Scatter plot + regression line (approximate)
plt.figure(figsize=(10, 6))
sns.regplot(x=y_test, y=y_pred, scatter_kws={'alpha':0.6}, line_kws={"color": "red"})
plt.xlabel("Actual ML Values")
plt.ylabel("Predicted ML Values")
plt.title("Regression Accuracy Plot (Actual vs Predicted)")
plt.grid(True)
plt.tight_layout()
plt.show()

# Side-by-side comparison of actual vs predicted values
comparison_df = pd.DataFrame({"Actual Value": y_test.values, "Prediction": y_pred})
comparison_sample = comparison_df.sample(30, random_state=1).sort_index()

comparison_sample.plot(kind='bar', figsize=(14, 6))
plt.title("Actual vs Predicted Values for 30 Random Samples")
plt.xlabel("Sample")
plt.ylabel("Earthquake Magnitude (ML)")
plt.tight_layout()
plt.grid(True)
plt.show()

# === 10. Visualization: Error Distribution ===
errors = y_test - y_pred
plt.figure(figsize=(8, 6))
sns.histplot(errors, kde=True, bins=30, color='orange')
plt.title("Error Distribution (Actual - Predicted)")
plt.xlabel("Error")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

# === 11. Visualization: Feature Importance ===
feature_names = df_transformed.drop(columns=['ML']).columns
importances = model.feature_importances_
indices = np.argsort(importances)[::-1]

plt.figure(figsize=(10, 6))
sns.barplot(x=importances[indices], y=feature_names[indices], palette="viridis")
plt.title("Feature Importance")
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.tight_layout()
plt.show()

# === 12. Plot One of the Decision Trees from the Random Forest ===
plt.figure(figsize=(20, 10))
tree = model.estimators_[0]  # Select the first tree
plot_tree(tree,
          feature_names=feature_names,
          filled=True,
          rounded=True,
          max_depth=3,  # limit depth for readability
          fontsize=10)
plt.title("One of the Trees in the Random Forest (max_depth=3)")
plt.tight_layout()
plt.show()
