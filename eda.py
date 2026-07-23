import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# =====================================
# Exploratory Data Analysis (EDA)
# Meaningful Questions:
# 1. How many passengers are there?
# 2. How many survived?
# 3. Does gender affect survival?
# 4. Which class had the highest survival?
# 5. Are there missing values?
# =====================================

# Display all rows and columns (optional)
pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)

# Load the dataset
df = pd.read_csv("Titanic-Dataset.csv")

# Display first 10 rows
print("First 10 Rows:")
print(df.head(10))

# Display last 10 rows
print("\nLast 10 Rows:")
print(df.tail(10))

# Display random 10 rows
print("\nRandom 10 Rows:")
print(df.sample(10))

# Display dataset shape
print("\nShape of Dataset:")
print(df.shape)

# Display column names
print("\nColumn Names:")
print(df.columns)

# Display data types
print("\nData Types:")
print(df.dtypes)

# Display complete dataset information
print("\nDataset Information:")
df.info()

# Display statistical summary
print("\nStatistical Summary:")
print(df.describe(include='all'))

# Display missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Display duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# =====================================
# Answers to Meaningful Questions
# =====================================

print("\n1. Total Number of Passengers:")
print(len(df))

print("\n2. Number of Passengers Who Survived:")
print(df["Survived"].value_counts())

print("\n3. Survival Based on Gender:")
print(pd.crosstab(df["Sex"], df["Survived"]))

print("\n4. Survival Based on Passenger Class:")
print(pd.crosstab(df["Pclass"], df["Survived"]))

print("\n5. Missing Values:")
print(df.isnull().sum())

# =====================================
# Data Visualization
# =====================================

# 1. Histogram - Age Distribution
plt.figure(figsize=(6,4))
plt.hist(df["Age"].dropna(), bins=20)
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of Passengers")
plt.show()

# 2. Count Plot - Survival Count
plt.figure(figsize=(6,4))
sns.countplot(x="Survived", data=df)
plt.title("Survival Count")
plt.xlabel("Survived (0 = No, 1 = Yes)")
plt.ylabel("Count")
plt.show()

# 3. Count Plot - Gender Distribution
plt.figure(figsize=(6,4))
sns.countplot(x="Sex", data=df)
plt.title("Gender Distribution")
plt.xlabel("Gender")
plt.ylabel("Count")
plt.show()

# 4. Box Plot - Fare
plt.figure(figsize=(6,4))
sns.boxplot(x=df["Fare"])
plt.title("Fare Distribution (Outliers)")
plt.xlabel("Fare")
plt.show()

# 5. Heatmap - Correlation
plt.figure(figsize=(8,6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

print("\n========== EDA Conclusion ==========")
print("1. The dataset contains passenger information from the Titanic.")
print("2. Missing values are present in Age, Cabin, and Embarked.")
print("3. There are no duplicate records.")
print("4. Passenger class and gender show an association with survival.")
print("5. The Fare column contains some outliers.")
print("EDA Completed Successfully.")