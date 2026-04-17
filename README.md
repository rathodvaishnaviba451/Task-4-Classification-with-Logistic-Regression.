# 🧠 Logistic Regression - Binary Classification

## 📌 Task Overview

This project is part of an AI & ML internship task. The objective is to build a **binary classification model** using **Logistic Regression** and evaluate its performance using standard metrics.

---

## 🎯 Objective

* Build a binary classifier using Logistic Regression
* Understand evaluation metrics like confusion matrix, precision, recall, and ROC-AUC
* Learn about sigmoid function and threshold tuning

---

## 📂 Dataset

* **Dataset Used:** Breast Cancer Wisconsin Dataset
* It contains features computed from digitized images of breast masses.
* Target variable:

  * `0` → Malignant
  * `1` → Benign

---

## 🛠 Tools & Libraries

* Python
* Pandas
* NumPy
* Matplotlib
* Scikit-learn

---

## ⚙️ Steps Performed

### 1. Data Loading

* Loaded dataset using `sklearn.datasets`

### 2. Train-Test Split

* Split data into 80% training and 20% testing

### 3. Feature Scaling

* Applied **StandardScaler** to normalize features

### 4. Model Training

* Used **Logistic Regression** model

### 5. Predictions

* Generated predictions on test data
* Computed prediction probabilities

### 6. Evaluation Metrics

* Confusion Matrix
* Precision, Recall, F1-score
* ROC-AUC Score
* ROC Curve Visualization

### 7. Threshold Tuning

* Adjusted decision threshold (default = 0.5) to improve performance

---

## 📊 Results

* Model achieved high accuracy on test data
* ROC-AUC score indicates strong classification performance
* Threshold tuning shows trade-off between precision and recall

---

## 📉 Key Concepts

### 🔹 Logistic Regression

A classification algorithm that predicts probability of a class using a sigmoid function.

### 🔹 Sigmoid Function

Maps any real value to a value between 0 and 1.

### 🔹 Confusion Matrix

Shows:

* True Positives
* True Negatives
* False Positives
* False Negatives

### 🔹 Precision vs Recall

* **Precision:** Correct positive predictions out of total predicted positives
* **Recall:** Correct positive predictions out of actual positives

### 🔹 ROC-AUC Curve

* ROC curve plots True Positive Rate vs False Positive Rate
* AUC (Area Under Curve) measures overall model performance

---

## 🚀 How to Run

1. Clone the repository:

```
git clone <your-repo-link>
```

2. Install dependencies:

```
pip install pandas numpy matplotlib scikit-learn
```

3. Run the script:

```
python your_script_name.py
```

## ✅ Conclusion

Logistic Regression is a simple yet powerful algorithm for binary classification. With proper preprocessing and evaluation, it can achieve strong performance on real-world datasets.

---

## 📤 Submission

* GitHub repository link submitted as per instructions.

---

## ✍️ Author

*VAISHNAVIBA RATHOD
