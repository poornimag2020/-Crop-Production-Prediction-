# 🌾 Crop Production Prediction Using Random Forest Regression

## 📌 Project Overview
This project uses Machine Learning to predict agricultural crop production based on state, district, crop year, season, crop type, and cultivated area. A Random Forest Regression algorithm is used to train the model and predict crop production.

## 🎯 Objectives
- Analyze agricultural crop production data.
- Perform data cleaning and preprocessing.
- Convert categorical features using One-Hot Encoding.
- Train a Random Forest Regression model.
- Predict crop production using input features.
- Evaluate model performance.

## 📂 Dataset
The dataset contains the following features:
- State_Name
- District_Name
- Crop_Year
- Season
- Crop
- Area
- Production (Target Variable)

## 🛠️ Technologies & Libraries
- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Machine Learning

## 🤖 Machine Learning Algorithm
**Random Forest Regression**

The model predicts continuous crop production values using multiple agricultural features.

## ⚙️ Model Evaluation
The model performance is evaluated using:
- R² Score
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)

## 🚀 Installation & Execution

**1. Clone the repository**
```bash
git clone https://github.com/your-username/Crop-Production-Prediction-ML.git
```

**2. Navigate to the project folder**
```bash
cd Crop-Production-Prediction-ML
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Run the Streamlit application**
```bash
streamlit run app.py
```

## 📁 Project Structure
```text
Crop-Production-Prediction-ML/
│
├── app.py
├── crop_production.csv
├── requirements.txt
└── README.md
```

## 💡 Expected Outcome
An interactive Streamlit application that allows users to enter agricultural details and obtain predicted crop production values.

## 👩‍💻 Author
Poornima G

## 🔖 Tags
#Python #MachineLearning #RandomForest #Streamlit #DataScience #CropProductionPrediction
