# Import necessary libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
import numpy as np

# Set style for better looking plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

print("=== Data Analysis with Pandas and Visualization with Matplotlib ===\n")

# Load the Iris dataset
# Task 1: Load and Explore the Dataset
print("TASK 1: LOADING AND EXPLORING THE DATASET")
print("=" * 50)

try:
    # Load the Iris dataset
    iris = load_iris()
    
    # Create DataFrame
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    df['species'] = iris.target
    df['species'] = df['species'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})
    
    print("Dataset loaded successfully!")
    print(f"Dataset shape: {df.shape}")
    
except Exception as e:
    print(f"Error loading dataset: {e}")
    exit()

# Display first few rows
print("\nFirst 5 rows of the dataset:")
print(df.head())

# Display dataset information
print("\nDataset Information:")
print(df.info())

# Check for missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Since there are no missing values in this dataset, let's demonstrate cleaning with a hypothetical scenario
print("\nData cleaning demonstration:")
print("No missing values found in this dataset. If there were missing values, we would:")
print("- Fill with mean/median for numerical columns")
print("- Fill with mode for categorical columns")
print("- Or drop rows/columns with excessive missing values")

# Display basic dataset statistics
print("\nDataset Description:")
print(df.describe())

# Task 2: Data Visualization
# Task 2: Basic Data Analysis
print("\n\nTASK 2: BASIC DATA ANALYSIS")
print("=" * 50)

# Basic statistics
print("Basic Statistics for Numerical Columns:")
print(df.describe())

# Group by species and compute statistics
print("\nGrouped by Species - Mean Values:")
species_group = df.groupby('species').mean()
print(species_group)

# Additional analysis
print("\nAdditional Analysis:")
print(f"Number of unique species: {df['species'].nunique()}")
print(f"Species distribution:\n{df['species'].value_counts()}")

# Find patterns and interesting findings
print("\nInteresting Findings:")
max_sepal_length = df.loc[df['sepal length (cm)'].idxmax()]
min_sepal_length = df.loc[df['sepal length (cm)'].idxmin()]

print(f"Largest sepal length: {max_sepal_length['sepal length (cm)']} cm (Species: {max_sepal_length['species']})")
print(f"Smallest sepal length: {min_sepal_length['sepal length (cm)']} cm (Species: {min_sepal_length['species']})")

# Correlation analysis
print("\nCorrelation between numerical features:")
correlation_matrix = df.select_dtypes(include=[np.number]).corr()
print(correlation_matrix)

# Task 3: Data Visualization
# Task 3: Data Visualization
print("\n\nTASK 3: DATA VISUALIZATION")
print("=" * 50)

# Create a figure with subplots
fig, axes = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle('Iris Dataset Analysis - Multiple Visualizations', fontsize=16, fontweight='bold')

# Visualization 1: Line Chart (Trend of measurements across samples)
print("Creating Visualization 1: Line Chart")
plt.subplot(2, 2, 1)
# Let's create a trend line for first 30 samples to show pattern
sample_indices = range(30)
plt.plot(sample_indices, df['sepal length (cm)'].iloc[:30], marker='o', label='Sepal Length', linewidth=2)
plt.plot(sample_indices, df['petal length (cm)'].iloc[:30], marker='s', label='Petal Length', linewidth=2)
plt.xlabel('Sample Index')
plt.ylabel('Length (cm)')
plt.title('Trend of Sepal and Petal Lengths (First 30 Samples)')
plt.legend()
plt.grid(True, alpha=0.3)

# Visualization 2: Bar Chart (Average measurements per species)
print("Creating Visualization 2: Bar Chart")
plt.subplot(2, 2, 2)
species_means = df.groupby('species').mean()
features = ['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)']
x_pos = np.arange(len(species_means.index))
width = 0.2

for i, feature in enumerate(features):
    plt.bar(x_pos + i*width, species_means[feature], width, label=feature.replace(' (cm)', ''))

plt.xlabel('Species')
plt.ylabel('Average Measurement (cm)')
plt.title('Average Measurements by Species')
plt.xticks(x_pos + width*1.5, species_means.index)
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.grid(True, alpha=0.3)

# Visualization 3: Histogram (Distribution of sepal length)
print("Creating Visualization 3: Histogram")
plt.subplot(2, 2, 3)
plt.hist(df['sepal length (cm)'], bins=15, alpha=0.7, color='skyblue', edgecolor='black')
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Frequency')
plt.title('Distribution of Sepal Length')
plt.grid(True, alpha=0.3)

# Add vertical lines for mean and median
mean_sepal = df['sepal length (cm)'].mean()
median_sepal = df['sepal length (cm)'].median()
plt.axvline(mean_sepal, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_sepal:.2f}cm')
plt.axvline(median_sepal, color='green', linestyle='--', linewidth=2, label=f'Median: {median_sepal:.2f}cm')
plt.legend()

# Visualization 4: Scatter Plot (Sepal length vs Petal length)
print("Creating Visualization 4: Scatter Plot")
plt.subplot(2, 2, 4)
colors = {'setosa': 'red', 'versicolor': 'blue', 'virginica': 'green'}

for species in df['species'].unique():
    species_data = df[df['species'] == species]
    plt.scatter(species_data['sepal length (cm)'], 
                species_data['petal length (cm)'], 
                c=colors[species], 
                label=species, 
                alpha=0.7,
                s=60)

plt.xlabel('Sepal Length (cm)')
plt.ylabel('Petal Length (cm)')
plt.title('Sepal Length vs Petal Length by Species')
plt.legend()
plt.grid(True, alpha=0.3)

# Add correlation coefficient
correlation = df['sepal length (cm)'].corr(df['petal length (cm)'])
plt.text(0.05, 0.95, f'Correlation: {correlation:.3f}', 
         transform=plt.gca().transAxes, 
         bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

plt.tight_layout()
plt.show()

# Additional Visualization: Box Plot
print("\nCreating Additional Visualization: Box Plot")
plt.figure(figsize=(12, 6))
df_melted = pd.melt(df, id_vars=['species'], 
                    value_vars=['sepal length (cm)', 'sepal width (cm)', 
                               'petal length (cm)', 'petal width (cm)'],
                    var_name='Measurement', value_name='Value')

sns.boxplot(x='Measurement', y='Value', hue='species', data=df_melted)
plt.title('Distribution of Measurements by Species')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Summary of Visualizations
# Summary and Observations
print("\n\nSUMMARY AND OBSERVATIONS")
print("=" * 50)

print("Key Findings:")
print("1. Dataset Overview:")
print(f"   - Total samples: {len(df)}")
print(f"   - Features: {len(df.columns) - 1} numerical features + 1 categorical target")
print(f"   - Species distribution: 50 samples each of setosa, versicolor, and virginica")

print("\n2. Statistical Insights:")
print(f"   - Setosa has the smallest petals but relatively wide sepals")
print(f"   - Virginica has the largest overall measurements")
print(f"   - Strong positive correlation between sepal length and petal length")

print("\n3. Visualization Insights:")
print("   - Line chart shows natural variation in measurements across samples")
print("   - Bar chart clearly shows measurement differences between species")
print("   - Histogram reveals normal-like distribution of sepal lengths")
print("   - Scatter plot shows clear clustering by species")

print("\n4. Technical Implementation:")
print("   - Successfully loaded and cleaned dataset")
print("   - Performed comprehensive statistical analysis")
print("   - Created multiple customized visualizations")
print("   - Added proper labels, titles, and legends for clarity")

print("\nConclusion:")
print("The analysis successfully demonstrates data loading, cleaning, analysis, and visualization")
print("using pandas and matplotlib. The Iris dataset shows clear patterns that can be used")
print("for classification tasks, with distinct clusters for each species.")