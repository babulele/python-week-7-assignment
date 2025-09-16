# Import libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# Load dataset
iris = load_iris(as_frame=True)
df = iris.frame

# Display first rows
print("First five rows:")
print(df.head())

# Explore structure
print("\nDataset Info:")
print(df.info())

# Check missing values
print("\nMissing values per column:")
print(df.isnull().sum())

# Clean (no missing values in this dataset, but let's show handling)
df = df.dropna()


# Basic statistics
print("\nStatistical Summary:")
print(df.describe())

# Grouping: average petal length per species
grouped = df.groupby("target")["petal length (cm)"].mean()
print("\nAverage Petal Length per Species:")
print(grouped)

# Line Chart (trend example: cumulative petal length by sample index)
df["petal length (cm)"].plot(kind="line", figsize=(8,4), title="Petal Length Trend")
plt.xlabel("Sample Index")
plt.ylabel("Petal Length (cm)")
plt.show()

# Bar Chart (average petal length by species)
species_names = iris.target_names
avg_petal = df.groupby("target")["petal length (cm)"].mean()

plt.bar(species_names, avg_petal)
plt.title("Average Petal Length by Species")
plt.xlabel("Species")
plt.ylabel("Petal Length (cm)")
plt.show()

# Histogram (distribution of sepal length)
plt.hist(df["sepal length (cm)"], bins=20, color="skyblue", edgecolor="black")
plt.title("Distribution of Sepal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Frequency")
plt.show()

# Scatter Plot (sepal length vs petal length)
sns.scatterplot(
    data=df,
    x="sepal length (cm)",
    y="petal length (cm)",
    hue=df["target"].map(dict(enumerate(species_names))),
    palette="Set1"
)
plt.title("Sepal Length vs Petal Length by Species")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.show()

# Findings & Observations
print("\nFindings & Observations:")
print("1. The dataset has 150 rows, 5 columns, and no missing values.")
print("2. Petal length shows stronger variation across species than sepal length.")
print("3. Setosa has the smallest petals, Versicolor medium, Virginica the largest.")
print("4. Visualizations confirm clear species separation, especially in petal-related features.")
