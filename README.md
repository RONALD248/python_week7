# Iris Dataset Analysis - Week 7 Assignment

## Project Overview

This project demonstrates comprehensive **data analysis**, **data cleaning**, and **data visualization** techniques using the classic **Iris dataset**. The assignment showcases practical applications of pandas for data manipulation, matplotlib for visualization, and seaborn for enhanced graphics.

## Objectives

- ✅ Load and explore the Iris dataset
- ✅ Perform data cleaning and handle missing values
- ✅ Conduct statistical analysis and data exploration
- ✅ Create multiple visualizations to represent data patterns
- ✅ Identify insights and correlations in the dataset
- ✅ Generate comprehensive analysis reports

## Dataset Information

**Iris Dataset Details:**
- **Total Samples:** 150 (50 per species)
- **Features:** 4 numerical measurements
  - Sepal length (cm)
  - Sepal width (cm)
  - Petal length (cm)
  - Petal width (cm)
- **Target:** 3 species
  - Setosa
  - Versicolor
  - Virginica

## Project Structure

```
python_week7/
├── Assignment.py          # Main analysis script
└── README.md             # Project documentation
```

## Installation

### Prerequisites

Ensure you have Python 3.7+ installed on your system.

### Required Libraries

Install the required dependencies using pip:

```bash
pip install pandas matplotlib seaborn scikit-learn numpy
```

Or install from a requirements file (if available):

```bash
pip install -r requirements.txt
```

## Usage

Run the analysis script from the command line:

```bash
python Assignment.py
```

The script will:
1. Load the Iris dataset
2. Display dataset exploration information
3. Perform statistical analysis
4. Generate multiple visualizations
5. Print summary and observations

## Features & Tasks

### Task 1: Loading and Exploring the Dataset

- Loads the Iris dataset using `sklearn.datasets.load_iris()`
- Creates a pandas DataFrame with proper column names
- Maps numeric species targets to readable species names
- Displays:
  - Dataset shape and structure
  - First 5 rows of data
  - Dataset information and data types
  - Missing value checks
  - Basic descriptive statistics

### Task 2: Basic Data Analysis

- Computes statistical summaries grouped by species
- Performs correlation analysis between numerical features
- Identifies maximum and minimum values
- Analyzes species distribution
- Key findings:
  - Setosa has the smallest petals but relatively wide sepals
  - Virginica has the largest overall measurements
  - Strong positive correlation between sepal length and petal length

### Task 3: Data Visualization

Four main visualizations are created:

1. **Line Chart**
   - Shows trends in sepal and petal lengths across first 30 samples
   - Helps visualize natural variation in measurements

2. **Bar Chart**
   - Displays average measurements for each species
   - Compares all 4 features side-by-side
   - Clearly shows measurement differences between species

3. **Histogram**
   - Visualizes the distribution of sepal length
   - Includes mean and median reference lines
   - Shows approximately normal distribution

4. **Scatter Plot**
   - Plots sepal length vs petal length
   - Color-coded by species
   - Displays correlation coefficient
   - Shows clear clustering by species

**Additional Visualization:**
- **Box Plot**: Distribution of all measurements by species using seaborn

## Key Findings

### Statistical Insights

```
Species Distribution:
- Setosa: 50 samples
- Versicolor: 50 samples
- Virginica: 50 samples

Correlation Analysis:
Strong positive correlation between:
- Sepal length and Petal length (0.872)
- Sepal length and Petal width (0.818)
- Petal length and Petal width (0.963)
```

### Data Patterns

- **Setosa:** Distinct cluster with smallest petals, widest sepals relative to length
- **Versicolor:** Intermediate measurements, overlaps slightly with Virginica
- **Virginica:** Largest measurements overall, distinct cluster

## Technologies Used

| Technology | Purpose |
|-----------|---------|
| **Python 3** | Programming language |
| **Pandas** | Data manipulation and analysis |
| **NumPy** | Numerical computations |
| **Matplotlib** | Data visualization |
| **Seaborn** | Enhanced statistical graphics |
| **Scikit-learn** | Machine learning library (dataset) |

## Code Structure

```python
# 1. Import Libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
import numpy as np

# 2. Load Dataset
iris = load_iris()
df = pd.DataFrame(data=iris.data, columns=iris.feature_names)

# 3. Data Exploration
df.head()
df.info()
df.describe()

# 4. Statistical Analysis
df.groupby('species').mean()
correlation_matrix = df.corr()

# 5. Visualization
# Multiple plots and charts created here

# 6. Summary Report
# Key findings printed to console
```

## Output

The script produces:
- **Console Output:** Detailed analysis reports and statistics
- **Visualizations:** Multiple matplotlib plots displayed in windows
- **Data Summaries:** Grouped statistics and correlation matrices

## Key Learnings

This assignment demonstrates:

1. **Data Loading & Exploration**
   - How to load datasets from external sources
   - Understanding dataset structure and metadata

2. **Data Cleaning & Preparation**
   - Handling missing values (none in this case)
   - Data type conversions
   - Mapping categorical values

3. **Statistical Analysis**
   - Descriptive statistics
   - Grouping and aggregation
   - Correlation analysis

4. **Data Visualization**
   - Creating multiple chart types
   - Customizing plots with labels and legends
   - Using color schemes effectively
   - Adding statistical annotations

5. **Python Libraries**
   - Working with pandas DataFrames
   - Matplotlib subplot management
   - Seaborn for enhanced visualizations

## Conclusion

The Iris dataset analysis successfully demonstrates the complete data science workflow:
- **Loading** → **Cleaning** → **Analysis** → **Visualization**

The clear patterns in the data show that the Iris dataset is well-suited for classification tasks, with distinct clusters for each species. This foundational understanding can be extended to machine learning applications like classification algorithms.

## Author

Assignment completed as part of **Python Week 7** coursework.

## License

This project uses the Iris dataset, which is publicly available and commonly used for educational purposes.

---

**Last Updated:** November 13, 2025
