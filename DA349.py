# Import libraries
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA

# Load dataset
data = pd.read_csv("orders.csv", parse_dates=['Date'], index_col='Date')

# Display data
print(data.head())

# Plot data
plt.plot(data)
plt.title("Food Delivery Orders Over Time")
plt.xlabel("Date")
plt.ylabel("Orders")
plt.show()

# Build ARIMA model
model = ARIMA(data['Orders'], order=(2,1,2))
model_fit = model.fit()

# Forecast next 7 days
forecast = model_fit.forecast(steps=7)

print("Forecasted Orders:")
print(forecast)

# Plot forecast
plt.plot(data, label='Actual')
plt.plot(forecast, label='Forecast', color='red')
plt.legend()
plt.show()