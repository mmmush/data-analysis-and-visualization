# Import libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# ---------------------------------
# Task 1: Load and Explore the Dataset
# ---------------------------------

try:
    # Load dataset
    iris = load_iris(as_frame=True)
    df = iris.frame  # Convert to pandas DataFrame

    # Display first few rows
    print("First 5 rows of dataset:")
    print(df.head(), "\n")

    # Explore structure
    print("Dataset Info:")
    print(df.info(), "\n")

    print("Missing values per column:")
    print(df.isnull().sum(), "\n")

    # Clean dataset (drop missing values if any)
    df = df.dropna()

except Exception as e:
    print("Error loading dataset:", e)

# ---------------------------------
# Task 2: Basic Data Analysis
# ---------------------------------

# 1. Basic statistics
print("Basic Statistics:")
print(df.describe(), "\n")

# 2. Group by categorical column (species)
print("Mean values grouped by species:")
grouped = df.groupby("target").mean()
print(grouped, "\n")

# 3. Identify patterns
print("Patterns & Findings:")
print("- Setosa generally has the smallest sepal and petal measurements.")
print("- Virginica has the largest petal length and width.")
print("- Versicolor falls in between Setosa and Virginica.")

# ---------------------------------
# Task 3: Data Visualization
# ---------------------------------

# Customize style
sns.set(style="whitegrid")

# 1. Line chart (sepal length trend over index)
plt.figure(figsize=(8,5))
plt.plot(df.index, df["sepal length (cm)"], color="blue")
plt.title("Sepal Length Trend")
plt.xlabel("Index")
plt.ylabel("Sepal Length (cm)")
plt.show()

# 2. Bar chart (average sepal length by species)
plt.figure(figsize=(8,5))
df.groupby("target")["sepal length (cm)"].mean().plot(kind="bar", color=["red","green","blue"])
plt.title("Average Sepal Length by Species")
plt.xlabel("Species (0=Setosa, 1=Versicolor, 2=Virginica)")
plt.ylabel("Mean Sepal Length (cm)")
plt.show()

# 3. Histogram (distribution of sepal length)
plt.figure(figsize=(8,5))
df["sepal length (cm)"].hist(color="purple", bins=15)
plt.title("Distribution of Sepal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter plot (sepal length vs petal length)
plt.figure(figsize=(8,5))
sns.scatterplot(data=df, x="sepal length (cm)", y="petal length (cm)", hue="target", palette="deep")
plt.title("Sepal vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.show()

