import streamlit as st
import pandas as pd
import os
import json
from main import run_automl_training

# Page Configuration
st.set_page_config(page_title="AutoML Studio", layout="wide")
st.title("AutoML Training Studio")

# Ensure output directory exists
OUTPUT_DIR = "./outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Step 1: Dataset Upload
st.header("Step 1: Upload Dataset")

# Optional: Add an on_change callback to clear results if a new file is uploaded
def reset_training_state():
    st.session_state.is_trained = False
    st.session_state.training_results = None

uploaded_file = st.file_uploader("Upload CSV file", type=["csv"], on_change=reset_training_state)

if uploaded_file is not None:
    # Read the data
    df = pd.read_csv(uploaded_file)
    
    # Calculate total missing values
    total_missing = df.isna().sum().sum()
    
    # Step 2: Data Analysis 
    st.header("Data Analysis Logs")
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Rows", df.shape[0])
    col2.metric("Total Columns", df.shape[1])
    col3.metric("Missing Values", total_missing)
    
    with st.expander("View Detailed Column Logs (Data Types & Missing Values)"):
        # Create a summary dataframe for the logs
        summary_df = pd.DataFrame({
            "Data Type": df.dtypes.astype(str),
            "Missing Values": df.isna().sum(),
            "% Missing": (df.isna().sum() / len(df) * 100).round(2).astype(str) + "%",
            "Unique Values": df.nunique()
        })
        st.dataframe(summary_df, width='stretch')
        
    st.write("### Data Preview")
    st.dataframe(df.head(5), width='stretch')
    
    st.divider()

    # Step 3: Model Configuration
    st.header("Configure Training")
    
    # Target Selection
    target_col = st.selectbox("Select Target Column", df.columns, on_change=reset_training_state)
    
    # Show info about the selected target
    target_dtype = df[target_col].dtype
    target_unique = df[target_col].nunique()
    st.info(f"**Target Column Info:** Datatype is `{target_dtype}` with `{target_unique}` unique values.")
    
    # Auto-suggest problem type based on target datatype
    suggested_problem = "Classification" if target_dtype in ['object', 'bool'] or target_unique < 20 else "Regression"
    
    col_a, col_b = st.columns(2)
    
    with col_a:
        prob_type = st.radio(
            "Problem Type", 
            ["Classification", "Regression"], 
            index=0 if suggested_problem == "Classification" else 1,
            on_change=reset_training_state
        )
        
        # Conditional Missing Value Imputation
        if total_missing > 0:
            imputation = st.selectbox("Missing Value Imputation", ["Median", "Mean", "Most Frequent"], on_change=reset_training_state)
        else:
            st.info("No missing values detected. Imputation is not required.")
            imputation = None
            
        scaling = st.selectbox("Scaling Method", ["Standardization", "Normalization", "Robust"], on_change=reset_training_state)
        
    with col_b:
        if prob_type == "Classification":
            models = ["Logistic Regression", "Random Forest", "Decision Tree", "SVM", "KNN", "XGBoost"]
        else:
            models = ["Linear Regression", "Random Forest", "Decision Tree", "SVR", "Gradient Boosting", "XGBoost"]
            
        model_choice = st.selectbox("Select Machine Learning Model", models, on_change=reset_training_state)
        
        # Encoding selection
        encoding = st.selectbox(
            "Categorical Encoding", 
            ["One-Hot Encoding", "Ordinal Encoding"], 
            help="One-Hot is best for linear models but drops columns with >15 unique values. Ordinal keeps all columns and is best for Tree/Ensemble models.",
            on_change=reset_training_state
        )
        
        # Conditional Hyperparameter Display
        st.write("Advanced Settings")
        n_estimators = None # Default value if not used
        
        # Only show the slider if the model is an ensemble method (Forest or Boosting)
        if "forest" in model_choice.lower() or "boost" in model_choice.lower():
            n_estimators = st.slider("Number of Trees (for ensemble models)", min_value=10, max_value=200, value=100, step=10, on_change=reset_training_state)
        else:
            st.write(f"*No tree-based hyperparameters available for {model_choice}.*")

    st.divider()

    # --- Initialize Session State ---
    if "is_trained" not in st.session_state:
        st.session_state.is_trained = False
    if "training_results" not in st.session_state:
        st.session_state.training_results = None

    # --- Training Model ---
    if st.button("Train Model", type="primary", width='stretch'):
        
        # Reset the file pointer for the backend engine to read it again
        uploaded_file.seek(0) 
        
        with st.spinner(f"Training {model_choice} model... Please wait."):
            try:
                # Prepare hyperparameters
                hyperparams = {}
                if n_estimators is not None:
                    hyperparams["n_estimators"] = n_estimators
                
                # Run the backend engine
                results = run_automl_training(
                    file_path=uploaded_file,
                    target_column=target_col,
                    problem_type=prob_type,
                    selected_model_name=model_choice,
                    scaling_type=scaling,
                    imputation_type=imputation,
                    encoding_type=encoding,
                    hyperparameters=hyperparams,
                    output_dir=OUTPUT_DIR
                )
                
                # Save the results to session state so they persist
                st.session_state.training_results = results
                st.session_state.is_trained = True
                
                st.success("Training Complete!")

            except Exception as e:
                st.error(f"An error occurred during training: {str(e)}")
                st.session_state.is_trained = False

    # --- Display Metrics & Downloads (Outside the Train button block) ---
    if st.session_state.is_trained and st.session_state.training_results is not None:
        results = st.session_state.training_results
        
        # Display Metrics
        st.subheader("Model Performance")
        metrics = results["metrics"]
        
        # Dynamically create columns for numerical metrics
        metric_cols = st.columns(len([k for k in metrics.keys() if k != "confusion_matrix"]))
        col_idx = 0
        for key, value in metrics.items():
            if key != "confusion_matrix":
                metric_cols[col_idx].metric(label=key.replace("_", " ").title(), value=round(value, 4))
                col_idx += 1
                
        # Confusion Matrix
        if prob_type == "Classification" and "confusion_matrix" in metrics:
            st.write("### Confusion Matrix")
            
            # Convert the raw matrix (list of lists) into a DataFrame for clean rendering
            cm_df = pd.DataFrame(metrics["confusion_matrix"])
            
            # Add generic row/column labels for clarity
            cm_df.index = [f"Actual Class {i}" for i in cm_df.index]
            cm_df.columns = [f"Predicted Class {i}" for i in cm_df.columns]
            
            st.dataframe(cm_df, width='stretch')
        
        # Downloads
        st.subheader("Download Trained Assets")
        dl_col1, dl_col2 = st.columns(2)
        
        model_file_name = results["download_files"]["model_file"]
        features_file_name = results["download_files"]["features_file"]
        
        model_path = os.path.join(OUTPUT_DIR, model_file_name)
        features_path = os.path.join(OUTPUT_DIR, features_file_name)
        
        with open(model_path, "rb") as f:
            dl_col1.download_button(
                label="Download Model (.pkl)",
                data=f,
                file_name=model_file_name,
                mime="application/octet-stream"
            )
            
        with open(features_path, "rb") as f:
            dl_col2.download_button(
                label="Download Features Metadata (.json)",
                data=f,
                file_name=features_file_name,
                mime="application/json"
            )