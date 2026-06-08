import os
import json
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, MinMaxScaler, RobustScaler, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Models
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier, XGBRegressor

# Metrics
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    r2_score, mean_squared_error, mean_absolute_error, confusion_matrix
)

# Classification & Regression Models
CLASSIFICATION_MODELS = {
    "logistic regression": (LogisticRegression, {"max_iter": 2000, "class_weight": "balanced"}),
    "random forest": (RandomForestClassifier, {"class_weight": "balanced"}),
    "random forest classifier": (RandomForestClassifier, {"class_weight": "balanced"}),
    "decision tree": (DecisionTreeClassifier, {"class_weight": "balanced"}),
    "decision tree classifier": (DecisionTreeClassifier, {"class_weight": "balanced"}),
    "svm": (SVC, {"class_weight": "balanced"}),
    "svm classifier": (SVC, {"class_weight": "balanced"}),
    "knn": (KNeighborsClassifier, {}),
    "xgboost": (XGBClassifier, {}),
    "xgboost classifier": (XGBClassifier, {})
}

REGRESSION_MODELS = {
    "linear regression": (LinearRegression, {}),
    "random forest": (RandomForestRegressor, {}),
    "random forest regressor": (RandomForestRegressor, {}),
    "decision tree": (DecisionTreeRegressor, {}),
    "decision tree regressor": (DecisionTreeRegressor, {}),
    "svr": (SVR, {}),
    "svr regressor": (SVR, {}),
    "gradient boosting": (GradientBoostingRegressor, {}),
    "gradient boosting regressor": (GradientBoostingRegressor, {}),
    "xgboost": (XGBRegressor, {}),
    "xgboost regressor": (XGBRegressor, {})
}

def get_model_instance(problem_type: str, model_name: str, hyperparameters: dict = None):
    # Dynamically use hyperparameter.
    if hyperparameters is None:
        hyperparameters = {}

    normalized_name = str(model_name).lower().replace("_", " ").replace("-", " ").strip()
    is_classification = str(problem_type).lower() == "classification"
    
    # Using random state for selected models
    if normalized_name not in ["linear regression", "logistic regression", "knn", "svm", "svm classifier", "svr", "svr regressor"]:
         hyperparameters["random_state"] = 42

    model_registry = CLASSIFICATION_MODELS if is_classification else REGRESSION_MODELS
    
    if normalized_name not in model_registry:
        raise ValueError(f"Model '{model_name}' is not recognized for {problem_type}.")
        
    ModelClass, default_kwargs = model_registry[normalized_name]
    final_kwargs = {**default_kwargs, **hyperparameters}
    
    try:
        return ModelClass(**final_kwargs)
    except TypeError as e:
        raise ValueError(f"Invalid hyperparameter provided for {model_name}: {str(e)}")


def run_automl_training(file_path: str, target_column: str, problem_type: str, 
                        selected_model_name: str, scaling_type: str, imputation_type: str, 
                        encoding_type: str, hyperparameters: dict, output_dir: str):
    
    # Ensure the output directory exists before we try to save anything
    os.makedirs(output_dir, exist_ok=True)
    
    df = pd.read_csv(file_path)
    
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in dataset.")
        
    # Always drop rows where the target variable is missing
    df = df.dropna(subset=[target_column])
        
    # Drop columns that are 100% empty (NaN)
    df = df.dropna(axis=1, how='all')
    
    X = df.drop(target_column, axis=1)
    y = df[target_column]
    raw_feature_list = X.columns.tolist()
    
    # Target Processing
    is_classification = str(problem_type).lower() == "classification"
    
    if is_classification:
        le = LabelEncoder()
        y = le.fit_transform(y.astype(str))
        joblib.dump(le, os.path.join(output_dir, "label_encoder.pkl"))
    else:
        y = pd.to_numeric(y, errors='coerce')
        
    # Categorical Column Processing
    bool_cols = X.select_dtypes(include=['bool']).columns
    X[bool_cols] = X[bool_cols].astype(str)
    
    raw_cat_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
    
    selected_encoding = str(encoding_type).lower().strip()
    
    if selected_encoding == "ordinal":
        # Ordinal encoding handles high cardinality well, so we keep all categorical columns
        cat_cols = raw_cat_cols
        dropped_cats = []
        encoder_step = ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))
    else:
        # Default to One-Hot Encoding: Filter out high cardinality to prevent memory explosion
        cat_cols = [col for col in raw_cat_cols if X[col].nunique() < 15]
        dropped_cats = set(raw_cat_cols) - set(cat_cols)
        X = X.drop(columns=dropped_cats)
        encoder_step = ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
        
    num_cols = X.select_dtypes(include=['number']).columns.tolist()
    
    # Dynamic Missing Value Imputation Selection
    valid_imputers = ["mean", "median", "most_frequent"]
    if imputation_type:
        selected_imputer = str(imputation_type).lower().replace(" ", "_")
        if selected_imputer not in valid_imputers:
            selected_imputer = "median"
    else:
        selected_imputer = "median" # Fallback

    # Preprocessing pipelines
    scaler_step = None
    if str(scaling_type).lower() == "standardization":
        scaler_step = ("scaler", StandardScaler())
    elif str(scaling_type).lower() == "normalization":
        scaler_step = ("scaler", MinMaxScaler())
    elif str(scaling_type).lower() == "robust":  
        scaler_step = ("scaler", RobustScaler())
        
    num_steps = [("imputer", SimpleImputer(strategy=selected_imputer))]
    if scaler_step:
        num_steps.append(scaler_step)
        
    num_pipeline = Pipeline(num_steps)
    
    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        encoder_step
    ])
    
    preprocessor = ColumnTransformer([
        ("num", num_pipeline, num_cols),
        ("cat", cat_pipeline, cat_cols)
    ])
    
    # Stratify y for classification to maintain class distribution
    if is_classification:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    else:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = get_model_instance(problem_type, selected_model_name, hyperparameters)
    
    full_pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("model", model)
    ])

    # Final Fit
    full_pipeline.fit(X_train, y_train)
    predictions = full_pipeline.predict(X_test)
    
    # Metrics
    metrics_results = {}
    if is_classification:
        metrics_results["accuracy"] = float(accuracy_score(y_test, predictions))
        metrics_results["precision"] = float(precision_score(y_test, predictions, average="weighted", zero_division=0))
        metrics_results["recall"] = float(recall_score(y_test, predictions, average="weighted", zero_division=0))
        metrics_results["f1_score"] = float(f1_score(y_test, predictions, average="weighted", zero_division=0))
        metrics_results["confusion_matrix"] = confusion_matrix(y_test, predictions).tolist()
    else:
        metrics_results["r2_score"] = float(r2_score(y_test, predictions))
        metrics_results["mean_squared_error"] = float(mean_squared_error(y_test, predictions))
        metrics_results["mean_absolute_error"] = float(mean_absolute_error(y_test, predictions))
        
    try:
        encoded_names = full_pipeline.named_steps["preprocessing"].get_feature_names_out().tolist()
    except Exception:
        encoded_names = ["Feature names could not be extracted"]

    # Save the model
    clean_model_name = str(selected_model_name).lower().replace(' ', '_').replace('-', '_')
    model_filename = f"{clean_model_name}_model.pkl"
    model_save_path = os.path.join(output_dir, model_filename)
    features_save_path = os.path.join(output_dir, "feature_columns.json")
    
    joblib.dump(full_pipeline, model_save_path)
    
    with open(features_save_path, "w") as f:
        json.dump({
            "original_features": raw_feature_list, 
            "dropped_high_cardinality_features": list(dropped_cats),
            "encoded_features": encoded_names
        }, f)
        
    return {
        "metrics": metrics_results,
        "download_files": {
            "model_file": model_filename,
            "features_file": "feature_columns.json"
        }
    }