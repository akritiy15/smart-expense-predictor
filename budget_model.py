import pandas as pd
from sklearn.linear_model import LinearRegression
import numpy as np

def train_budget_model():
    """
    Groups expenses by month and trains a Linear Regression model 
    to predict the next month's total budget requirement.
    """
    df = pd.read_csv('dataset.csv')
    
    # 1. Parse dates and extract Month Period
    df['Date'] = pd.to_datetime(df['Date'])
    
    # to_period('M') extracts just the Year and Month (e.g., 2023-01)
    df['Month_Period'] = df['Date'].dt.to_period('M')
    
    # 2. Automatically group by Month to calculate total monthly spending
    monthly_data = df.groupby('Month_Period')['Amount'].sum().reset_index()
    
    # 3. Create a numeric continuous time index for Linear Regression (1, 2, 3...)
    # since Linear Regression cannot process datetime objects directly
    monthly_data['Month_Index'] = np.arange(1, len(monthly_data) + 1)
    
    # 4. Train Linear Regression model (X = Time, y = Total Budget)
    X = monthly_data[['Month_Index']] 
    y = monthly_data['Amount']        
    
    lr_model = LinearRegression()
    lr_model.fit(X, y)
    
    # Identify the current/latest month so we know what 'next month' means
    latest_month_index = monthly_data['Month_Index'].max()
    
    return lr_model, latest_month_index, monthly_data

def predict_next_month_budget(lr_model, latest_month_index):
    """
    Predicts the expense budget for the exact next month.
    """
    next_month_index = latest_month_index + 1
    
    # Predict based on the trained trajectory
    prediction = lr_model.predict([[next_month_index]])
    return prediction[0]

if __name__ == "__main__":
    model, last_index, m_data = train_budget_model()
    print("--- Monthly Aggregated Data ---")
    print(m_data)
    
    pred = predict_next_month_budget(model, last_index)
    print(f"\n🔮 Predicted budget for upcoming Month #{last_index + 1}: ₹{pred:.2f}")
