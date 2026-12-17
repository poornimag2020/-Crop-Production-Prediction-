# 🌾 Crop Production Prediction Using Random Forest Regression

## 📌 Project Overview

This project focuses on predicting agricultural crop production using Machine Learning techniques. The **Random Forest Regression Algorithm** is used to predict crop production based on different agricultural and geographical features such as state, district, crop year, season, crop type, and cultivated area.

The main objective is to develop a Machine Learning model that can estimate crop production using historical agricultural data.

---

## 🎯 Project Objectives

- To analyze agricultural crop production data.
- To understand the structure and characteristics of the dataset.
- To identify and handle missing values.
- To convert categorical features into numerical values.
- To perform data preprocessing and feature selection.
- To train a Random Forest Regression model.
- To predict crop production using test data.
- To evaluate model performance using regression metrics.

---

## 📂 Dataset Information

**Dataset Name:** `crop_production.csv`

**Dataset Dimensions:**
- Total Rows: 246,091
- Total Columns: 7

### Dataset Columns

| Column Name | Description |
|:---|:---|
| State_Name | Name of the agricultural state |
| District_Name | Name of the district |
| Crop_Year | Year of crop production |
| Season | Agricultural season |
| Crop | Name of the cultivated crop |
| Area | Total cultivated area |
| Production | Total crop production (Target Variable) |

### 🎯 Output Column

**Target Variable: `Production`**

The Production column is the dependent variable (Y). The remaining six columns are independent variables (X), which are used to predict crop production.

---

## 🛠️ Technologies & Libraries Used

- **Python** – Programming language.
- **NumPy** – Numerical operations.
- **Pandas** – Data loading and manipulation.
- **Matplotlib** – Data visualization.
- **Seaborn** – Statistical data visualization.
- **Scikit-learn** – Machine Learning algorithms and preprocessing.

### Machine Learning Algorithm

**Random Forest Regressor**

Random Forest Regression is an ensemble Machine Learning algorithm that combines multiple decision trees to generate predictions. It is used for predicting continuous numerical values.

---

# 🔄 Project Workflow

## Step 1: Import Required Libraries

Import the necessary Python libraries for data processing and Machine Learning.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
```

## Step 2: Load the Dataset

```python
df = pd.read_csv("crop_production.csv")
df
```

## Step 3: Understand the Dataset

Check the number of rows and columns.

```python
df.shape
```

**Output:**

```text
(246091, 7)
```

Display column names.

```python
df.columns
```

Check data types.

```python
df.dtypes
```

## Step 4: Convert Categorical Columns

```python
df["State_Name"] = df["State_Name"].astype("object")
df["District_Name"] = df["District_Name"].astype("object")
df["Season"] = df["Season"].astype("object")
df["Crop"] = df["Crop"].astype("object")
```

## Step 5: Explore the Dataset

Display the first five rows.

```python
df.head()
```

Display the last five rows.

```python
df.tail()
```

## Step 6: Check Missing Values

```python
df.isnull().sum()
```

**Output:**

```text
State_Name          0
District_Name       0
Crop_Year           0
Season              0
Crop                0
Area                0
Production       3730
```

The Production column contains 3,730 missing values.

## Step 7: Handle Missing Values

Fill the missing values in the Production column using the mode value.

```python
df["Production"] = df["Production"].fillna(
    df["Production"].mode()[0]
)
```

Check missing values again.

```python
df.isnull().sum()
```

**Result:** All missing values are handled.

## Step 8: Label Encoding

Label Encoding converts categorical values into numerical representations.

```python
from sklearn.preprocessing import LabelEncoder

lab = LabelEncoder()

df["State_Name"] = lab.fit_transform(df["State_Name"])
df["District_Name"] = lab.fit_transform(df["District_Name"])
df["Season"] = lab.fit_transform(df["Season"])
df["Crop"] = lab.fit_transform(df["Crop"])
```

## Step 9: Check Production Values

```python
df1 = df["Production"].value_counts()
df1
```

## Step 10: Feature Selection

Separate the independent and dependent variables.

**Independent Variables (X):**

- State_Name
- District_Name
- Crop_Year
- Season
- Crop
- Area

```python
x = df.iloc[:, :-1]
x
```

**Dependent Variable (Y):**

- Production

```python
y = df.iloc[:, -1]
y
```

## Step 11: Split the Dataset

Split the dataset into training and testing data.

```python
from sklearn.model_selection import train_test_split

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.30,
    random_state=42
)
```

**Dataset Split:**

- Training Data: 70%
- Testing Data: 30%
- Random State: 42

**Output Shapes:**

```text
X_train: 172263 × 6
X_test:   73828 × 6
Y_train: 172263
Y_test:   73828
```

## Step 12: Import Random Forest Regressor

```python
from sklearn.ensemble import RandomForestRegressor
```

## Step 13: Create the Model

Initialize the Random Forest Regressor with 100 decision trees.

```python
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)
```

## Step 14: Train the Model

```python
model.fit(x_train, y_train)
```

**Output:**

```text
RandomForestRegressor(random_state=42)
```

## Step 15: Make Predictions

```python
y_pred = model.predict(x_test)

print(y_pred)
```

**Output:**

```text
[7.609970e+02 3.553000e+01 1.654900e+02 ...
 8.105080e+03 8.039426e+04 5.088000e+01]
```

## Step 16: Model Evaluation

Evaluate the model using R² Score, Mean Absolute Error, and Root Mean Squared Error.

```python
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

import numpy as np

print("R2 Score:", r2_score(y_test, y_pred))

print(
    "R2 Score (%):",
    r2_score(y_test, y_pred) * 100
)

print(
    "MAE:",
    mean_absolute_error(y_test, y_pred)
)

print(
    "RMSE:",
    np.sqrt(mean_squared_error(y_test, y_pred))
)
```

---

# 📊 Model Performance & Results

The Random Forest Regression model was evaluated using the testing dataset.

### Evaluation Results

| Evaluation Metric | Result |
|:---|---:|
| R² Score | 0.8451 |
| R² Score (%) | 84.51% |
| Mean Absolute Error (MAE) | 110276.14 |
| Root Mean Squared Error (RMSE) | 5258706.41 |

### Understanding Evaluation Metrics

**1. R² Score**

Measures how well the model explains the variation in the target variable. The obtained score is approximately 84.51%.

**2. Mean Absolute Error (MAE)**

Measures the average absolute difference between actual and predicted production values.

**3. Root Mean Squared Error (RMSE)**

Measures prediction errors by giving greater weight to larger errors.

### Final Result

The Random Forest Regression model achieved an R² score of approximately **84.51%** on the test dataset.

---

## 📌 Key Learnings

- Understanding agricultural datasets using Pandas.
- Exploring dataset dimensions, columns, and data types.
- Handling missing values using statistical methods.
- Applying Label Encoding to categorical features.
- Selecting independent and dependent variables.
- Splitting data into training and testing sets.
- Implementing Random Forest Regression.
- Training Machine Learning models.
- Predicting continuous numerical values.
- Evaluating regression models using R² Score, MAE, and RMSE.

---

## 🚀 Conclusion

This project demonstrates the implementation of a Machine Learning regression model for agricultural crop production prediction.

The Random Forest Regressor was trained using historical crop production data and achieved an R² score of approximately 84.51%.

This project provided practical experience in data preprocessing, feature selection, model training, prediction, and regression evaluation.

---

## 👩‍💻 Author

**Poornima G**

*Aspiring Data Scientist | Machine Learning Enthusiast*

- **GitHub:** [Poornima G](https://github.com/poornimag2020)
- **LinkedIn:** [Poornima G](https://www.linkedin.com/in/poornima-g-/)

---

## 🏷️ Skills & Tags

`Python` `Pandas` `NumPy` `Machine Learning` `Random Forest Regression` `Scikit-learn` `Data Preprocessing` `Label Encoding` `Regression` `Crop Production Prediction` `Data Analysis`
