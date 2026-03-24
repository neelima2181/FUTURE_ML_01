import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import os

def prepare_data(df):
    df_feat = df.copy()
    df_feat['Year'] = df_feat['Date'].dt.year
    df_feat['Month'] = df_feat['Date'].dt.month
    df_feat['Day'] = df_feat['Date'].dt.day
    df_feat['DayOfWeek'] = df_feat['Date'].dt.dayofweek
    df_feat['IsWeekend'] = df_feat['DayOfWeek'].apply(lambda x: 1 if x >= 5 else 0)
    df_feat['Sales_Lag1'] = df_feat['Sales'].shift(1)
    df_feat['Sales_Lag7'] = df_feat['Sales'].shift(7)
    df_feat = df_feat.dropna()
    return df_feat

def main():
    print("Loading data...")
    if os.path.exists('sales_data.csv'):
        df = pd.read_csv('sales_data.csv', parse_dates=['Date'])
    elif os.path.exists('superstore.csv'):
        df = pd.read_csv('superstore.csv', parse_dates=['Date'])
    else:
        print("Data file not found.")
        return

    print("Engineering features...")
    df_feat = prepare_data(df)
    features = ['Year', 'Month', 'Day', 'DayOfWeek', 'IsWeekend', 'Sales_Lag1', 'Sales_Lag7']
    X = df_feat[features]
    y = df_feat['Sales']
    
    test_size = 60
    X_train, X_test = X[:-test_size], X[-test_size:]
    y_train, y_test = y[:-test_size], y[-test_size:]
    
    print("Training Random Forest Regressor...")
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    print("Evaluating Model...")
    y_pred = model.predict(X_test)
    
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    
    print(f"Model Evaluation Metrics:")
    print(f"MAE:  {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")

if __name__ == "__main__":
    main()
