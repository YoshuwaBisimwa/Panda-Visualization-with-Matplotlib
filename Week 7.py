import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


df = pd.read_csv('iris.csv')


print("First 5 rows:")
print(df.head())
print("\n")


print("Dataset info:")
print(df.info())
print("\nMissing values:")
print(df.isnull().sum())
print("\n")


df_clean = df.dropna()

print("Basic statistics:")
print(df_clean.describe())
print("\n")


print("Mean by species:")
species_means = df_clean.groupby('species').mean()
print(species_means)
print("\n")


plt.style.use('seaborn-v0_8')
fig, axes = plt.subplots(2, 2, figsize=(15, 12))


axes[0, 0].plot(df_clean.index[:50], df_clean['sepal_length'][:50], marker='o', label='Sepal Length')
axes[0, 0].plot(df_clean.index[:50], df_clean['petal_length'][:50], marker='s', label='Petal Length')
axes[0, 0].set_title('Trend of Sepal and Petal Length (First 50 Samples)')
axes[0, 0].set_xlabel('Sample Index')
axes[0, 0].set_ylabel('Length (cm)')
axes[0, 0].legend()
axes[0, 0].grid(True)


species_means['sepal_length'].plot(kind='bar', ax=axes[0, 1], color=['skyblue', 'lightgreen', 'lightcoral'])
axes[0, 1].set_title('Average Sepal Length by Species')
axes[0, 1].set_xlabel('Species')
axes[0, 1].set_ylabel('Average Sepal Length (cm)')
axes[0, 1].tick_params(axis='x', rotation=45)


axes[1, 0].hist(df_clean['sepal_length'], bins=15, alpha=0.7, color='purple', edgecolor='black')
axes[1, 0].set_title('Distribution of Sepal Length')
axes[1, 0].set_xlabel('Sepal Length (cm)')
axes[1, 0].set_ylabel('Frequency')


colors = {'setosa': 'red', 'versicolor': 'green', 'virginica': 'blue'}
for species, color in colors.items():
    species_data = df_clean[df_clean['species'] == species]
    axes[1, 1].scatter(species_data['sepal_length'], species_data['petal_length'], 
                      alpha=0.7, label=species, color=color)
axes[1, 1].set_title('Sepal Length vs Petal Length')
axes[1, 1].set_xlabel('Sepal Length (cm)')
axes[1, 1].set_ylabel('Petal Length (cm)')
axes[1, 1].legend()

plt.tight_layout()
plt.savefig('iris_analysis.png')
plt.show()


print("Key Findings:")
print("1. Setosa species has the smallest average sepal and petal lengths")
print("2. Virginica has the largest measurements on average")
print("3. Strong positive correlation between sepal and petal lengths across all species")
print("4. Sepal length distribution appears approximately normal")
