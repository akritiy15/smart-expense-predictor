import streamlit as st
import pandas as pd
from expense_model import train_classification_models, predict_category
from budget_model import train_budget_model, predict_next_month_budget

# Basic web app configurations
st.set_page_config(page_title="Smart Expense Predictor", layout="wide", initial_sidebar_state="expanded")

# App Header
st.title("Smart Expense Categorization & Budget Predictor")
st.write("""
Welcome! This complete Machine Learning project demonstrates a hybrid application using two core concepts:
1. **Classification (Expense Categorization):** Uses Natural Language Processing & numerical scaling to predict an expense's category.
2. **Regression (Budget Predictor):** Uses Linear Regression over time series data to predict how much money is required next month.
""")

# Cache models to optimize performance (they are only trained once on startup)
@st.cache_resource
def load_all_models():
    # Load and train Classification pipeline
    v, b_name, c_model, accs = train_classification_models()
    
    # Load and train Regression pipeline
    r_model, l_index, hist_data = train_budget_model()
    
    return (v, b_name, c_model, accs), (r_model, l_index, hist_data)

# Unpack cached data
class_data, reg_data = load_all_models()
vectorizer, best_class_name, class_model, class_accuracies = class_data
reg_model, last_month_index, historical_data = reg_data

st.divider()

# Create two interactive tabs for the dual-functionality
tab1, tab2 = st.tabs(["Categorize Expense (Classification)", "Predict Next Budget (Regression)"])

# -----------------
# TAB 1: Classification
# -----------------
with tab1:
    st.header("Categorize a New Expense")
    st.write("Enter details of an expense. Both the **text description** and **money value** are passed as input features.")
    
    # Two column layout for neat inputs
    colA, colB = st.columns(2)
    with colA:
        exp_desc = st.text_input("Expense Description:", placeholder="e.g. Purchased a new laptop bag")
    with colB:
        exp_amount = st.number_input("Amount Paid (₹):", min_value=0, step=10, value=500)
        
    if st.button("Predict Category", type="primary"):
        if exp_desc.strip() != "":
            # Make the prediction
            prediction = predict_category(exp_desc, exp_amount, vectorizer, class_model)
            
            st.success(f"### Predicted Category: **{prediction}**")
            st.info(f"Model Used: **{best_class_name}**")
        else:
            st.warning("Please provide a valid expense description first.")
            
    st.write("---")
    st.subheader("Classification Model Accuracies")
    
    m1, m2, m3 = st.columns(3)
    m1.metric("Decision Tree", f"{class_accuracies['Decision Tree']*100:.2f}%")
    m2.metric("Logistic Regression", f"{class_accuracies['Logistic Regression']*100:.2f}%")
    m3.metric("Naive Bayes", f"{class_accuracies['Naive Bayes']*100:.2f}%")

# -----------------
# TAB 2: Regression
# -----------------
with tab2:
    st.header("Forecast Next Month's Budget")
    st.write("""
    Here, our Linear Regression model analyzes all historical data, groups it by month, 
    and predicts your total required budget for the impending month.
    """)
    
    # Display historical aggregated metrics
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("Past Months Summary")
        display_df = historical_data.copy()
        display_df['Month_Period'] = display_df['Month_Period'].astype(str)
        st.dataframe(display_df[['Month_Period', 'Amount']], hide_index=True)
        
    with col2:
        st.subheader("Predict Future Spends")
        if st.button("Click to Predict Next Month's Budget", type="primary"):
            next_budget = predict_next_month_budget(reg_model, last_month_index)
            st.success(f"### Next Month Estimated Need: **₹{next_budget:,.2f}**")
            st.info("Algorithm Driven By: **Linear Regression**")

st.divider()

# Complete raw data expander (perfect for viva demonstration)
with st.expander("View Raw Training Database (dataset.csv)"):
    raw_df = pd.read_csv("dataset.csv")
    st.dataframe(raw_df, use_container_width=True)
