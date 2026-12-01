import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


df = pd.read_csv("../data/cleaned_house_rent.csv")

# -----------------------------
# Rent Distribution
# -----------------------------

plt.figure(figsize=(8, 5))
sns.histplot(df["Rent"], bins=30, kde=True)
plt.title("Distribution of Rent Prices")
plt.xlabel("Rent")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("../images/rent_distribution.png")
plt.close()

# -----------------------------
# Size vs Rent
# -----------------------------

plt.figure(figsize=(8, 5))
sns.scatterplot(
    data=df,
    x="Size",
    y="Rent"
)
plt.title("Property Size vs Rent")
plt.tight_layout()
plt.savefig("../images/size_vs_rent.png")
plt.close()

# -----------------------------
# Furnishing Status
# -----------------------------

plt.figure(figsize=(8, 5))
sns.boxplot(
    data=df,
    x="Furnishing Status",
    y="Rent"
)
plt.title("Rent by Furnishing Status")
plt.tight_layout()
plt.savefig("../images/furnishing_status.png")
plt.close()

# -----------------------------
# City Comparison
# -----------------------------

city_rent = (
    df.groupby("City")["Rent"]
    .mean()
    .sort_values()
)

plt.figure(figsize=(10, 6))
city_rent.plot(kind="barh")
plt.title("Average Rent by City")
plt.xlabel("Average Rent")
plt.tight_layout()
plt.savefig("../images/city_comparison.png")
plt.close()

print("EDA visualizations created successfully.")