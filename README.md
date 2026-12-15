# Complete Case Analysis (CCA) | Handling Missing Data in Machine Learning

[![Domain](https://img.shields.io/badge/Domain-Machine%20Learning-blue)](https://scikit-learn.org/)
[![Technique](https://img.shields.io/badge/Technique-Complete%20Case%20Analysis-red)](https://pandas.pydata.org/docs/)
[![Language](https://img.shields.io/badge/Language-Python-yellow)](https://www.python.org/)
[![Dataset](https://img.shields.io/badge/Dataset-Data%20Science%20Jobs-green)](./data_science_job.csv)

A practical exploration of **Complete Case Analysis (CCA)**, a missing-data handling technique that removes records containing missing values. This project uses a Data Science Jobs dataset to examine missing-value patterns, apply listwise deletion, and investigate how removing incomplete records can affect the distributions of the remaining data.

---

## Project Overview

Missing values are a common challenge in real-world datasets. They can affect statistical analysis, reduce the number of usable observations, and cause errors in machine learning workflows when they are not handled appropriately.

**Complete Case Analysis (CCA)**, also known as **listwise deletion**, is a simple approach to missing-data treatment. It removes a row whenever one or more selected columns contain missing values.

This project explores:

- How to identify and measure missing values.
- How to select relevant features for complete-case filtering.
- How to apply CCA using Pandas.
- How to compare data distributions before and after deletion.
- How to understand potential information loss and selection bias.

The goal is not simply to remove missing values, but to understand whether doing so is statistically reasonable for a given dataset.

## What Is Complete Case Analysis?

Complete Case Analysis retains only observations that contain valid values across the selected columns.

For example:

| Employee | Experience | Training Hours | Salary |
|---|---:|---:|---:|
| A | 2 | 40 | 50000 |
| B | 4 | NaN | 65000 |
| C | 3 | 35 | 55000 |
| D | NaN | 50 | 60000 |

After applying CCA to these columns, only employees A and C remain.

The basic Pandas operation is:

```python
complete_data = data.dropna()
```

You can also restrict deletion to selected columns:

```python
complete_data = data.dropna(
    subset=['experience', 'training_hours', 'current_salary']
)
```

This makes it possible to control which features determine whether a record is considered complete.

## Statistical Foundation: Missing Data Mechanisms

Understanding why values are missing is important before applying CCA.

There are three commonly discussed missing-data mechanisms:

### 1. Missing Completely At Random (MCAR)

The probability of a value being missing is unrelated to both observed and unobserved data.

CCA is most straightforward to justify under this assumption, although it can still reduce the available sample size.

### 2. Missing At Random (MAR)

The probability of missingness depends on other observed variables but not on the missing value itself, after accounting for the observed information.

CCA may introduce bias under MAR, depending on the missingness mechanism and analysis.

### 3. Missing Not At Random (MNAR)

The probability of missingness depends on the missing value itself or other unobserved information.

For example, employees with unusually high salaries may be less likely to disclose their income. Removing these incomplete records could distort the salary distribution.

**Key takeaway:** CCA should not be applied blindly. The missing-data mechanism, amount of information lost, and potential selection bias should be considered before choosing this approach.

---

## Project Workflow

The project follows a structured missing-data analysis workflow.

### 1. Missing Data Profiling

Identify missing observations and calculate the percentage of missing values in each feature.

```python
missing_percentage = data.isnull().mean() * 100
print(missing_percentage)
```

This helps identify columns with different levels of missingness.

### 2. Feature Selection and Missingness Threshold

Examine features with relatively low missing-value percentages before applying CCA.

A 5% missingness threshold can be used as an exploratory heuristic to identify candidate features. However, it is not a universal statistical rule or proof that deletion is safe.

The appropriate threshold depends on the dataset, analysis objective, and missing-data mechanism.

### 3. Complete Case Extraction

Apply `dropna()` to the selected features to retain records that have complete observations.

```python
selected_features = [
    'experience',
    'training_hours',
    'current_salary'
]

complete_data = data.dropna(subset=selected_features)
```

### 4. Data Distribution Comparison

Removing incomplete records can change the characteristics of a dataset. Therefore, compare the data before and after deletion.

**Continuous features**

- Compare distributions using histograms and KDE plots.
- Examine changes in mean and standard deviation.
- Check for changes in spread, skewness, and potential outliers.

**Categorical features**

- Compare category frequencies and proportions.
- Check whether particular categories become underrepresented.
- Identify categories that may disappear after filtering.

Similar distributions are useful evidence, but visual similarity alone does not prove that the data is unbiased or that the statistical distributions are identical.

### 5. Evaluate Information Loss

Measure how many records remain after filtering.

```python
original_rows = len(data)
remaining_rows = len(complete_data)

retained_percentage = (
    remaining_rows / original_rows
) * 100

print("Original rows:", original_rows)
print("Remaining rows:", remaining_rows)
print("Retained data (%):", retained_percentage)
```

A large reduction in sample size can increase uncertainty and reduce the amount of information available for downstream analysis.

---

## Complete Case Analysis: Evaluation Checklist

| Evaluation Area | What to Examine | Potential Risk |
|---|---|---|
| Missingness | Percentage of missing values | Excessive data loss |
| Missing-data mechanism | MCAR, MAR, or MNAR | Selection bias |
| Numerical features | Mean, standard deviation, distribution shape | Distribution shifts |
| Categorical features | Category proportions | Underrepresented groups |
| Retained observations | Number and percentage of remaining rows | Reduced sample size |
| Downstream analysis | Whether the retained sample is appropriate | Biased conclusions |

## Advantages and Limitations

### Advantages

- Simple to understand and implement.
- Easy to apply using Pandas.
- Produces a dataset without missing values in the selected columns.
- Useful as a baseline for comparing missing-data handling techniques.

### Limitations

- Can remove a substantial number of observations.
- May introduce selection bias when missingness is not MCAR.
- Can change the distribution of numerical and categorical features.
- May reduce statistical power and downstream model reliability.

## When Should You Use CCA?

CCA may be appropriate when:

- Missing values are limited.
- The missingness mechanism is reasonably consistent with MCAR.
- Enough observations remain after deletion.
- Distribution and sample-composition checks do not reveal concerning changes.

Consider alternatives such as mean, median, or mode imputation, KNN imputation, or model-based imputation when CCA removes too much information or may introduce bias.

---

## Dataset

This project uses the **Data Science Jobs Dataset**, available in the repository as:

```text
data_science_job.csv
```

The dataset is used to explore missing-value patterns and demonstrate the impact of complete-case filtering.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation and missing-value analysis |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Distribution and categorical plots |
| Scikit-learn | Machine learning utilities |
| Jupyter Notebook | Interactive experimentation |

## Repository Structure

```text
ML-Complete-Case-Analysis/
│
├── Complete-Case-Analysis.ipynb
├── data_science_job.csv
└── README.md
```

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/mani787060/ML-Complete-Case-Analysis.git

cd ML-Complete-Case-Analysis
```

### 2. Install Dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

### 3. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open `Complete-Case-Analysis.ipynb` and execute the cells to explore missing-value profiling, complete-case filtering, and distribution comparisons.

## Key Learning Outcomes

By working through this project, you can understand:

- How to identify and quantify missing data.
- How Complete Case Analysis works.
- The difference between MCAR, MAR, and MNAR.
- How listwise deletion affects dataset size.
- Why distribution comparisons matter after data cleaning.
- How to evaluate the trade-off between simplicity and information loss.

## Future Improvements

- Compare CCA with mean, median, and mode imputation.
- Explore KNN and other advanced imputation techniques.
- Compare the impact of different missingness percentages.
- Evaluate downstream model performance using consistent validation splits.
- Investigate how MCAR, MAR, and MNAR patterns affect the reliability of CCA.

## Author

**Mani Ratan**

- GitHub: [@mani787060](https://github.com/mani787060)
- LinkedIn: [Mani Ratan](https://linkedin.com/in/mani-ratan-159963289)
- Kaggle: [mani787060](https://www.kaggle.com/mani787060)

---

**If you find this project useful, consider giving the repository a star!**
