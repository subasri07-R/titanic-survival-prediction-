"""
generate_dataset.py
--------------------
Creates a synthetic but statistically realistic passenger dataset,
modeled on the well-known Titanic passenger dataset structure and
survival patterns (class, sex, age all affect survival probability).

This lets the project run fully offline while still reflecting the
same real-world trends (women/children/1st-class had higher survival).
"""

import numpy as np
import pandas as pd

np.random.seed(42)
N = 891  # same size as the classic Titanic dataset

# Passenger class: more people in 3rd class, fewer in 1st
pclass = np.random.choice([1, 2, 3], size=N, p=[0.24, 0.21, 0.55])

# Sex: roughly 65% male, 35% female (matches historical ratio)
sex = np.random.choice(["male", "female"], size=N, p=[0.65, 0.35])

# Age: mostly adults, some children, a few elderly
age = np.clip(np.random.normal(loc=29, scale=14, size=N), 0.5, 80).round(1)

# Fare depends on class
fare_base = {1: 84, 2: 20, 3: 13}
fare = np.array([np.random.exponential(fare_base[p]) for p in pclass]).round(2)

# Siblings/spouses and parents/children aboard
sibsp = np.random.poisson(0.5, size=N)
parch = np.random.poisson(0.4, size=N)

# Port of embarkation
embarked = np.random.choice(["S", "C", "Q"], size=N, p=[0.72, 0.19, 0.09])

# --- Survival probability model (mirrors real historical trends) ---
base = 0.15
prob = np.full(N, base, dtype=float)
prob += np.where(sex == "female", 0.50, 0.0)          # women more likely to survive
prob += np.where(pclass == 1, 0.30, np.where(pclass == 2, 0.15, 0.0))  # class matters
prob += np.where(age < 12, 0.20, 0.0)                  # children prioritized
prob -= np.where(age > 60, 0.10, 0.0)                  # elderly less likely
prob = np.clip(prob, 0.02, 0.97)

survived = np.random.binomial(1, prob)

df = pd.DataFrame({
    "PassengerId": np.arange(1, N + 1),
    "Survived": survived,
    "Pclass": pclass,
    "Sex": sex,
    "Age": age,
    "SibSp": sibsp,
    "Parch": parch,
    "Fare": fare,
    "Embarked": embarked,
})

# introduce some realistic missing values (like the real dataset has)
missing_age_idx = np.random.choice(N, size=int(N * 0.15), replace=False)
df.loc[missing_age_idx, "Age"] = np.nan

missing_embarked_idx = np.random.choice(N, size=2, replace=False)
df.loc[missing_embarked_idx, "Embarked"] = np.nan

df.to_csv("passenger_data.csv", index=False)
print("Dataset created: passenger_data.csv")
print(df.head())
print(f"\nShape: {df.shape}")
print(f"Overall survival rate: {df['Survived'].mean():.2%}")
