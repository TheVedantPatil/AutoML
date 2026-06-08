# 🚀 AutoML Training Studio 

AutoML Training Studio is a powerful, interactive, no-code Machine Learning web application built with **Streamlit** and **Scikit-Learn**. It allows users to upload raw datasets, configure preprocessing pipelines, train various machine learning models, and download the pkl models all from an intuitive graphical interface.

## ✨ Key Features

* **📊 Automated Data Profiling:** Upload a CSV and instantly view dataset dimensions, missing values, and detailed column-level metadata.
* **⚙️ Smart Preprocessing Engine:**
    * **Imputation:** Dynamically handles missing values using imputation such as - Mean, Median, Most Frequent.
    * **Scaling:** Choose between Standardization, Normalization, or Robust scaling.
    * **Intelligent Encoding:** Select between **One-Hot Encoding** (for linear models) or memory-efficient **Ordinal Encoding** (to safely handle high-cardinality categorical columns for tree-based models).
* **🧠 Comprehensive Model Selection:** 
    - **Classification:** Logistic Regression, Random Forest, Decision Tree, SVM, KNN, XGBoost.
    - **Regression:** Linear Regression, Random Forest, Decision Tree, SVR, Gradient Boosting, XGBoost.
* **📈 Rich Evaluation Metrics:** View R2, MSE, and MAE for regression, or Accuracy, Precision, Recall, F1-Score, and a cleanly formatted **Confusion Matrix** for classification tasks.
* **💾 Export Ready:** One-click downloads for your fully trained model pipeline (`.pkl`) and the exact feature encoding schema (`.json`).

---

## 🛠️ Project Structure

```text
├── app.py             # The Streamlit frontend UI and layout mapping
├── main.py            # The backend AutoML engine (data prep, pipelines, training)
├── requirements.txt   # Project dependencies
└── outputs/           # Automatically generated folder for trained models and JSONs
```

---
## How to Run the Project
1. Clone the Repository: 
```
git clone https://github.com/TheVedantPatil/AutoML.git
```
2. Install the Dependencies:
```
pip install requirements.txt
```
3. Run the Streamlit App: 
```
streamlit run app.py
```