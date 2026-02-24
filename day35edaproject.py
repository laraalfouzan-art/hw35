# =========================================
# FULL EDA – 7 STRUCTURED STEPS (CLEAN)
# =========================================

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

sns.set(style="whitegrid")
plt.rcParams["figure.figsize"] = (8,5)

# -----------------------------
# Step 1: Load & Overview
# -----------------------------
df = pd.read_csv("data/your_dataset.csv")

print("Shape:", df.shape)
print("\nMissing:\n", df.isna().sum())

num_cols = df.select_dtypes("number").columns
cat_cols = df.select_dtypes(["object","category"]).columns


# -----------------------------
# Step 2: Univariate Analysis
# -----------------------------
for col in num_cols:
    sns.histplot(df[col], kde=True)
    plt.title(f"{col} Distribution")
    plt.show()

for col in cat_cols:
    sns.countplot(x=col, data=df)
    plt.xticks(rotation=45)
    plt.show()


# -----------------------------
# Step 3: Bivariate Analysis
# -----------------------------
if len(num_cols) > 1:
    sns.pairplot(df[num_cols])
    plt.show()

for num in num_cols:
    for cat in cat_cols:
        sns.boxplot(x=cat, y=num, data=df)
        plt.xticks(rotation=45)
        plt.show()


# -----------------------------
# Step 4: Multivariate Analysis
# -----------------------------
sns.heatmap(df[num_cols].corr(), 
            annot=True, vmin=-1, vmax=1, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()


# -----------------------------
# Step 5: ML Implications
# -----------------------------
print("""
ML Actions:
- Transform skewed features
- Handle outliers
- Drop highly correlated features
- Consider feature interactions
""")


# -----------------------------
# Step 6: Ethical / Fairness Check
# -----------------------------
sensitive = [c for c in df.columns 
             if any(x in c.lower() for x in ["gender","race","zip"])]

print("Sensitive columns:", sensitive)


# -----------------------------
# Step 7: Key Insights Summary
# -----------------------------
print("""
Key Insights:
1. Check skewed distributions
2. Monitor outliers
3. Address multicollinearity
4. Watch for bias in sensitive features
""")