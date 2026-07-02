# Titanic Survival Prediction 🚢

A beginner data science project that predicts whether a passenger survived the Titanic disaster, using passenger details like class, sex, age, and fare.

## 📌 Project Overview
This project follows the complete data science workflow:
1. **Data Cleaning** — handled missing values in `Age` and `Embarked`
2. **Exploratory Data Analysis (EDA)** — visualized survival patterns by sex, class, and age using Matplotlib & Seaborn
3. **Feature Engineering** — encoded categorical variables (`Sex`, `Embarked`) into numeric form
4. **Model Building** — trained and compared two classification models:
   - Logistic Regression
   - Random Forest Classifier
5. **Evaluation** — measured accuracy, precision, recall, and visualized a confusion matrix
6. **Insights** — identified which features most influenced survival

## 🛠️ Tech Stack
- Python
- Pandas, NumPy
- Matplotlib, Seaborn
- Scikit-learn

## 📊 Results
- **Logistic Regression accuracy:** ~71.5%
- **Random Forest accuracy:** ~66.5%
- Sex, Fare, and Age were the most important features in predicting survival — consistent with the historical "women and children first" evacuation policy.

## 📁 Files
- `Titanic_Survival_Prediction.ipynb` — main notebook with full analysis
- `generate_dataset.py` — script that generates the passenger dataset
- `passenger_data.csv` — the dataset used for this project

## ▶️ How to Run
1. Install requirements: `pip install pandas numpy matplotlib seaborn scikit-learn`
2. Open `Titanic_Survival_Prediction.ipynb` in Jupyter Notebook or Google Colab
3. Run all cells

## 🙋 About
Created by Subasri R, B.Tech Artificial Intelligence & Data Science student, as a practice project applying skills from a Data Science internship.
