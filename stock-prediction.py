#PBl 1:- (Phase 1)
import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
 
 # Downloading stock market data for TCS
stock_symbol="ASIANPAINT.NS"
data = yf.download(stock_symbol, 
start="2020-01-01", end="2023-07-11")
if isinstance(data.columns, pd.MultiIndex): data.columns=data.columns.get_level_values(0)
# Display firs 5 rows.                                
print("Market data for Asian Paints")
print(data.head())
# Plot closing price trend
plt.figure()
plt.plot(data['Close'])
plt.title(f"{stock_symbol} Stock Price Trend")
plt.xlabel("Date")
plt.ylabel("Closing Price")



# Module 2:-
# Understanding the dataset structure 
print("Dataset Information:")
(data.info())
# Viewing statistical summary.
print("\Statistical Summary:")
print(data.describe())
#Checking missing values
print("\nMissing Values in Dataset:")
print(data.isnull().sum())
#Handling missing values.
data=data.dropna()
#Confirmation after Cleaning.\
print("\n Dataset shape after cleaning :")
print ("Rows:", data.shape[0])
print("Columns:", data.shape[1])
print("\n Column Names :")
print(list(data.columns))
#Save cleaned dataset
data.to_csv("INFY_cleaned_data.csv")
print("Cleaned data saved to successfully")

# Phase2:- Feature engineering
#Creating smart features from raw OHLCV data so the model can learn patterns.
# Goal:- Convert raw data into meaningful indicators that help in predictinon.
#1. Creating Movin averages.
#Moving average help detect trend.
# Creating 5,10,20 day moving average .
data['MA_5']=data['Close'].rolling(window=5).mean()
data['MA_10']=data['Close'].rolling(window=10).mean()
data['MA_20']=data['Close'].rolling(window=20).mean()
#2.Creating Volatility Features
# Volatility=Stadard deviation of price.
data['Volatility_10']=data['Close'].rolling(window=10).std()
data['Daily_Return']=data['Close'].pct_change()
#3.Creating Daily Return :-This shows % change from previous day.
data['Daily_Return']=data['Close'].pct_change()
#4. Creting Target Variable:- This tells model what to predict , we wil predict next day closing price.
data['Target']=data['Close'].shift(-1)
#5.Drop NaN (because rolling crestes empty values)
data=data.dropna()
#6.Checking our new data 
print(data.head())

#7.Adding Relative Strength Index (RSI)
delta = data['Close'].diff()
gain = delta.clip(lower=0)
loss = -delta.clip(upper=0)
avg_gain = gain.rolling(window=14).mean()
avg_loss = loss.rolling(window=14).mean()
rs = avg_gain/ avg_loss
data['RSI'] = 100-(100/(1+rs))
#8.Adding Bollinger Bands
data['BB_Middle'] = data['Close'].rolling(window=20).mean()
data['BB_Std'] = data['Close'].rolling(window=20).std()
data['BB_Upper'] = data['BB_Middle'] + (2*data['BB_Std'])
data['BB_Lower'] = data['BB_Middle'] - (2*data['BB_Std'])
#9.Adding Moving Average Convergence Divergence (MACD)
ema12 = data['Close'].ewm(span=12, adjust=False).mean()
ema26 = data['Close'].ewm(span=26, adjust=False).mean()
data['MACD'] = ema12 - ema26
#10. Dropping rows with NaN values after adding new features.
data=data.dropna()
print("Final Columns:", data.columns)



#Phase 3:- Model Building.
#1.Creating Target Variable:- we want to predict net day closing price.
# Creating target variable next day closing price.
data['Target']=data['Close'].shift(-1)
data=data.dropna()
#2.Seleting features (Input x and Output y)
#feature X
X=data[['Open','High','Low','Close','Volume',
        'MA_5','MA_10','MA_20',
        'Volatility_10','Daily_Return', 'RSI', 'BB_Upper', 'BB_Lower', 'MACD']]

#Target y
y=data['Target']
#3.Train-Test Split
#For time series we split Chronologically (not randomy)
#80% taining, 20% testing
split_index=int(len(data)*0.8)
X_train=X[:split_index]
X_test=X[split_index:]
y_train=y[:split_index]
y_test=y[split_index:]
#4.Traing linear regression model.
from sklearn.linear_model import LinearRegression
#creting model
model = LinearRegression()
#Train Model
model.fit(X_train, y_train)
print("Model training completed")
#5.make predictions
#predict ontest data
predictions=model.predict(X_test)
print("Predictions comleted.")
#6.model Evaluation 
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error, mean_absolute_percentage_error
import numpy as np
print("=" * 50)
print("EVALUATION METRICS")
print("=" * 50)
r2_lr = r2_score(y_test, predictions)
mae_lr =mean_absolute_error(y_test, predictions)
rmse_lr=np.sqrt(mean_squared_error(y_test, predictions))
mape_lr = mean_absolute_percentage_error(y_test, predictions) * 100
print("R2 Score:", r2_lr)
print("MAE:", mae_lr)
print("RMSE:", rmse_lr)
print("MAPE (%):", mape_lr)
print("\n" + "="*50)
print("NEXT DAY PREDICTION")
print("="*50)

# Take the last available row
latest_features = X.iloc[-1:]

next_day_prediction = model.predict(latest_features)

print("Last Available Date:", data.index[-1])
print("Predicted Next Day Closing Price:", next_day_prediction[0])

# Closing price trend graph.
import matplotlib.pyplot as plt
plt.figure(figsize=(10,5))
plt.plot(data.index, data['Close'])
plt.title("Closing Price Trend")
plt.xlabel("Date")
plt.ylabel("Closing Price")
plt.savefig("closing_price_trend_plot.png")


#Correlation heatmap
import seaborn as sns
corr=data.corr()
plt.figure(figsize=(8,6))
sns.heatmap(corr, annot=True)
plt.title("Correlation Heatmap")
plt.savefig("correlation_heatmap.png")

#Actual vs predicted graph
y_pred=model.predict(X_test)
plt.figure(figsize=(10,5))
plt.plot(y_test.values, label="Actual Price")
plt.plot(y_pred, label="Predicted Price")
plt.title("Actual vs Predicted Stock Price")
plt.xlabel("Time")
plt.ylabel("Stock Price")
plt.legend()
plt.savefig("Actual_vs_Predicted_plot.png")

#Residual /Error PLot
residuals=y_test - y_pred
plt.figure(figsize=(8,5))
plt.scatter(y_pred, residuals)
plt.axhline(y=0)
plt.title("Residual Plot Linear Regression")
plt.xlabel("Predicted Values")
plt.ylabel("Residuals")
plt.savefig("residual_plot.png")



# Adding Random Forest 
from sklearn.ensemble import RandomForestRegressor

#Create the Random Forest model
rf_model = RandomForestRegressor(n_estimators=100,random_state=42)

#Training the model
rf_model.fit(X_train, y_train)

#Make Predicions
rf_pred=rf_model.predict(X_test)

#Evaluating  the model
r2_rf =r2_score(y_test, rf_pred)
mae_rf=mean_absolute_error(y_test, rf_pred)
rmse_rf = np.sqrt(mean_squared_error(y_test,rf_pred))
mape_rf = np.mean(np.abs((y_test - rf_pred) / y_test)) * 100
print("R2 Score:", r2_rf)
print("MAE:", mae_rf)
print("RMSE:", rmse_rf)
print("MAPE :", mape_rf)
print("\n" + "="*50)
print("NEXT DAY PREDICTION")
print("="*50)
# Take the last available row
latest_features = X.iloc[-1:]

next_day_prediction_rf = rf_model.predict(latest_features)

print("Last Available Date:", data.index[-1])
print("Predicted Next Day Closing Price:", next_day_prediction_rf[0])

#Actual vs Predicted graph for random forest.
plt.figure(figsize=(10,5))
plt.plot(y_test.values, label="Actual Price")
plt.plot(rf_pred, label="Predicted Price")
plt.title("Actual vs Predicted Closing Price (Random Forest)")
plt.xlabel("Test Data Points")
plt.ylabel("Stock Price")
plt.legend()
plt.savefig("rf_actual_vs_predicted.png")

# Adding decisioon tree.
from sklearn.tree import DecisionTreeRegressor
#Create and train model 
dt_model=DecisionTreeRegressor(random_state=42)
# Train model
dt_model.fit(X_train, y_train)
#Make predictions
dt_pred=dt_model.predict(X_test)
#Evaluating Model.
r2_dt=r2_score(y_test, dt_pred)
mae_dt=mean_absolute_error(y_test, dt_pred)
rmse_dt=np.sqrt(mean_squared_error(y_test, dt_pred))
mape_dt=mean_absolute_percentage_error(y_test, dt_pred)*100
print("\nDecision Tree Performance:")
print("R2 Score:", r2_dt)
print("MAE:", mae_dt)
print("RMSE:", rmse_dt)
print("MAPE:", mape_dt)
#Next 5 day predictiions.
latest_features=X.iloc[-1:]
next_day_dt=dt_model.predict(latest_features)
print("\nDecision Tree Next day Predictions:", next_day_dt[0])

#Adding Support Vector machine (SVM).
#1. importing SVM + scaler
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
#2.Scaling the data.
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
#3.Create and train model.
svm_model = SVR(kernel='linear', C=1)
svm_model.fit(X_train_scaled, y_train)
#4.Making Predictions
svm_pred = svm_model.predict(X_test_scaled)
#5. Evaluating Model
r2_svm=r2_score(y_test, svm_pred)
mae_svm = mean_absolute_error(y_test, svm_pred)
rmse_svm = np.sqrt(mean_squared_error(y_test, svm_pred))
mape_svm = mean_absolute_percentage_error(y_test, svm_pred)*100
print("\nSVM Performance:")
print("R2 Score:", r2_svm)
print("RMSE:", rmse_svm)
print("MAPE:", mape_svm)
#6.Next Day Prediction
latest_feature_scaled = scaler.transform(X.iloc[-1:].values)
next_day_svm = svm_model.predict(latest_feature_scaled)
print("\nSVM Next Day Prediction:", next_day_svm[0])


#Creating cmparision table for both models.
comparison = pd.DataFrame({
    "Model": ["Linear Regression", "Random Forest", "Decision Tree", "Support Vector Machine"],
    "R2 score": [r2_lr, r2_rf, r2_dt, r2_svm],
    "MAE":[mae_lr, mae_rf, mae_dt, mae_svm],
    "RMSE": [rmse_lr, rmse_rf, rmse_dt, rmse_svm],
    "MAPE": [mape_lr, mape_rf, mape_dt, mape_svm]
})
print("\nModel Comparision Table:")
print(comparison)

# Checking overfitting, underfitting and generalization for all three models using training result data.
#Training prediction for each model
lr_train_pred=model.predict(X_train)
rf_train_pred=rf_model.predict(X_train)
dt_train_pred=dt_model.predict(X_train)
svm_train_pred=svm_model.predict(X_train_scaled)

Evaluation_table=pd.DataFrame({
    "Model": ["Linear Regression", "Random Forest", "Decision Tree", "Support Vector Machine"],
    "Train R2": [r2_score(y_train, lr_train_pred),
                 r2_score(y_train, rf_train_pred),
                 r2_score(y_train, dt_train_pred),
                r2_score(y_train, svm_train_pred)
                 ],
                 "Test R2": [r2_lr, r2_rf, r2_dt, r2_svm]
})
print("\nEvaluation Table:")
print(Evaluation_table)

#Creating combined comparison graph for both models
plt.figure(figsize=(10,5))
plt.plot(y_test.values, label="Actual Price")
plt.plot(predictions, label="Linear Regression")
plt.plot(rf_pred, label="Random Forest")
plt.plot(dt_pred, label="Decision Tree")
plt.plot(svm_pred, label="Support Vector Machine")
plt.title("Model Comparison: Actual vs Predictions")
plt.xlabel("Time")
plt.ylabel("Stock Price")
plt.legend()
plt.savefig("model_comparision_plot.png")
plt.show()


