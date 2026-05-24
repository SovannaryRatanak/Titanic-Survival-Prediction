# 🚢 Titanic Survival Prediction

A machine learning mini-project that predicts passenger survival on the Titanic using **Logistic Regression**. Built with Python, scikit-learn, and pandas inside a Jupyter Notebook.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Workflow](#workflow)
- [Features Used](#features-used)
- [Model Performance](#model-performance)
- [How to Run](#how-to-run)
- [Requirements](#requirements)
- [Sample Prediction](#sample-prediction)

---

## 📌 Overview

This project applies **binary classification** to one of the most iconic datasets in data science — the Titanic passenger manifest. The goal is to predict whether a passenger survived or not based on key features such as class, sex, and age.

> **Task:** Predict survival (`1 = Survived`, `0 = Did not survive`)  
> **Algorithm:** Logistic Regression  
> **Train/Test Split:** 80% / 20%

---

## 📊 Dataset

| Property        | Value                        |
|-----------------|------------------------------|
| File            | `Titanic-Dataset.csv`        |
| Rows            | 891 passengers               |
| Columns         | 12                           |
| Survival Rate   | ~38.4%                       |

**All columns:**

| Column        | Description                                    |
|---------------|------------------------------------------------|
| `PassengerId` | Unique passenger identifier                    |
| `Survived`    | Target variable (0 = No, 1 = Yes)             |
| `Pclass`      | Ticket class (1st, 2nd, 3rd)                  |
| `Name`        | Passenger name                                 |
| `Sex`         | Gender                                         |
| `Age`         | Age in years                                   |
| `SibSp`       | # of siblings/spouses aboard                  |
| `Parch`       | # of parents/children aboard                  |
| `Ticket`      | Ticket number                                  |
| `Fare`        | Passenger fare                                 |
| `Cabin`       | Cabin number                                   |
| `Embarked`    | Port of embarkation (C = Cherbourg, Q = Queenstown, S = Southampton) |

---

## 📁 Project Structure

```
Titanic-Survival-Prediction/
│
├── titanic_suvival_prediction.ipynb   # Main Jupyter Notebook
├── Titanic-Dataset.csv                # Raw dataset
└── README.md                          # Project documentation
```

---

## 🔄 Workflow

The notebook follows a clean, structured ML pipeline:

```
Data Loading → Preprocessing → Feature Selection → Model Training → Evaluation → Prediction
```

### 1. 📥 Data Loading
Load the CSV dataset using pandas and inspect the first few rows.

### 2. 🧹 Data Preprocessing
- Inspect data types and missing values with `df.info()` and `df.isnull().sum()`
- Fill missing `Age` values with the **column mean**
- Encode the `Sex` column: `male → 0`, `female → 1`

### 3. 🎯 Feature Selection
Three features are selected for training:

```python
X = df[['Pclass', 'Sex', 'Age']]
y = df['Survived']
```

### 4. 🏋️ Model Training
Split the data 80/20 and train a Logistic Regression model:

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LogisticRegression()
model.fit(X_train, y_train)
```

### 5. 📈 Model Evaluation
Evaluate using accuracy score and a full classification report (precision, recall, F1-score).

---

## 🔬 Features Used

| Feature  | Type        | Description                          |
|----------|-------------|--------------------------------------|
| `Pclass` | Numeric     | Passenger class (1 = Upper, 3 = Lower) |
| `Sex`    | Encoded     | Gender (0 = male, 1 = female)        |
| `Age`    | Numeric     | Passenger age (missing values imputed) |

---

## 📉 Model Performance

The Logistic Regression model is evaluated on the held-out 20% test set using:

- **Accuracy Score**
- **Classification Report** — Precision, Recall, F1-score per class

---

## ▶️ How to Run

1. **Clone the repository**
   ```bash
   git clone https://github.com/your-username/Titanic-Survival-Prediction.git
   cd Titanic-Survival-Prediction
   ```

2. **Install dependencies**
   ```bash
   pip install pandas scikit-learn jupyter
   ```

3. **Launch the notebook**
   ```bash
   jupyter notebook titanic_suvival_prediction.ipynb
   ```

4. **Run all cells** from top to bottom.

---

## 🧰 Requirements

| Library       | Purpose                          |
|---------------|----------------------------------|
| `pandas`      | Data loading and manipulation    |
| `scikit-learn`| ML model, train/test split, metrics |
| `jupyter`     | Interactive notebook environment |

Install all at once:
```bash
pip install pandas scikit-learn jupyter
```

---

## 🔮 Sample Prediction

After training, the model can predict survival for new, unseen passengers:

```python
new_passengers = pd.DataFrame({
    "Pclass": [1, 3],
    "Sex":    [0, 1],   # 0 = male, 1 = female
    "Age":    [25, 40]
})

predictions = model.predict(new_passengers)
# Output:
# Passenger 1: Did not survive
# Passenger 2: Survived
```

---

## 📚 Context

This project was built as a **Mini Project** for an Introduction to Machine Learning course, demonstrating:
- End-to-end ML workflow in Python
- Handling missing data
- Categorical encoding
- Binary classification with Logistic Regression
- Model evaluation with scikit-learn metrics

---

## 📄 License

This project is open source and available for educational use.
