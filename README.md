# Stock Price Prediction using Machine Learning

## Overview
This project predicts the next day closing price of stocks using machine learning models.

## Features
- Data collection using Yahoo Finance API
- Data cleaning and preprocessing
- Feature Engineering:
  - Moving Averages (MA_5, MA_10, MA_20)
  - Volatility
  - Daily Returns
  - RSI, MACD, Bollinger Bands
- Models used:
  - Linear Regression
  - Random Forest
  - Decision Tree
  - Support Vector Machine (SVM)

## Evaluation Metrics
- R² Score
- RMSE
- MAE
- MAPE

## Results
- Linear Regression performed best with R² ≈ 0.97
- Decision Tree showed overfitting
- SVM showed underfitting

## Visualizations
- Closing Price Trend
- Correlation Heatmap
- Actual vs Predicted Graph
- Residual Plot

## Future Improvements
- Hyperparameter tuning
- Classification (UP/DOWN prediction)
- Adding more datasets