# ============================================================
# Project 1: Weather Data Analysis and Prediction
# Author: Sourav Hati | Enrollment: ISL-869225
# Internship: Codec Technologies - Python Developer Internship
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────
# STEP 1: Generate Realistic Weather Dataset
# ─────────────────────────────────────────
print("=" * 55)
print("  WEATHER DATA ANALYSIS & PREDICTION SYSTEM")
print("  By: Sourav Hati | Codec Technologies 2026")
print("=" * 55)

np.random.seed(42)
dates = pd.date_range(start='2020-01-01', end='2024-12-31', freq='D')
n = len(dates)

# Simulate realistic temperature with seasonal pattern
day_of_year = np.array([d.timetuple().tm_yday for d in dates])
seasonal_temp = 25 + 10 * np.sin(2 * np.pi * (day_of_year - 80) / 365)
noise = np.random.normal(0, 2, n)
temperature = seasonal_temp + noise

# Simulate humidity and rainfall
humidity = 60 + 20 * np.cos(2 * np.pi * day_of_year / 365) + np.random.normal(0, 5, n)
humidity = np.clip(humidity, 20, 100)
rainfall = np.maximum(0, np.random.normal(3, 5, n))

df = pd.DataFrame({
    'Date': dates,
    'Temperature': temperature.round(2),
    'Humidity': humidity.round(2),
    'Rainfall': rainfall.round(2)
})
df.set_index('Date', inplace=True)

print(f"\n✅ Dataset created: {len(df)} days of weather data (2020–2024)")
print(f"\n📊 DATASET OVERVIEW:")
print(df.describe().round(2))

# ─────────────────────────────────────────
# STEP 2: Feature Engineering
# ─────────────────────────────────────────
df['Day_of_Year'] = df.index.dayofyear
df['Month'] = df.index.month
df['Year'] = df.index.year
df['Temp_7day_avg'] = df['Temperature'].rolling(window=7).mean()
df['Temp_30day_avg'] = df['Temperature'].rolling(window=30).mean()
df_clean = df.dropna()

print(f"\n✅ Features engineered: Day of Year, Month, Year, Rolling Averages")

# ─────────────────────────────────────────
# STEP 3: Train Linear Regression Model
# ─────────────────────────────────────────
features = ['Day_of_Year', 'Month', 'Year', 'Humidity', 'Rainfall', 'Temp_7day_avg']
X = df_clean[features]
y = df_clean['Temperature']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=False)

model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"\n🤖 MODEL PERFORMANCE:")
print(f"   Mean Absolute Error : {mae:.2f} °C")
print(f"   R² Score            : {r2:.4f} ({r2*100:.1f}% accuracy)")

# ─────────────────────────────────────────
# STEP 4: Predict Next 30 Days
# ─────────────────────────────────────────
last_date = df.index[-1]
future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=30, freq='D')

future_df = pd.DataFrame({
    'Day_of_Year': [d.dayofyear for d in future_dates],
    'Month': [d.month for d in future_dates],
    'Year': [d.year for d in future_dates],
    'Humidity': [65.0] * 30,
    'Rainfall': [2.5] * 30,
    'Temp_7day_avg': [df_clean['Temp_7day_avg'].iloc[-1]] * 30
})

future_temps = model.predict(future_df)

print(f"\n🔮 NEXT 30 DAYS TEMPERATURE FORECAST (Jan 2025):")
print(f"   Average Predicted Temp : {future_temps.mean():.2f} °C")
print(f"   Min Predicted Temp     : {future_temps.min():.2f} °C")
print(f"   Max Predicted Temp     : {future_temps.max():.2f} °C")

# ─────────────────────────────────────────
# STEP 5: Plot Everything
# ─────────────────────────────────────────
fig, axes = plt.subplots(3, 1, figsize=(14, 14))
fig.suptitle('Weather Data Analysis & Prediction\nSourav Hati | Codec Technologies 2026',
             fontsize=14, fontweight='bold', y=1.01)

# Plot 1: Full temperature history
ax1 = axes[0]
monthly_avg = df['Temperature'].resample('ME').mean()
ax1.plot(monthly_avg.index, monthly_avg.values, color='#e74c3c', linewidth=1.5, label='Monthly Avg Temp')
ax1.fill_between(monthly_avg.index, monthly_avg.values, alpha=0.2, color='#e74c3c')
ax1.set_title('Historical Temperature Trend (2020–2024)', fontweight='bold')
ax1.set_ylabel('Temperature (°C)')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Plot 2: Actual vs Predicted
ax2 = axes[1]
test_dates = df_clean.index[-len(y_test):]
ax2.plot(test_dates[:180], y_test.values[:180], label='Actual', color='#2ecc71', linewidth=1.2)
ax2.plot(test_dates[:180], y_pred[:180], label='Predicted', color='#e67e22', linewidth=1.2, linestyle='--')
ax2.set_title('Actual vs Predicted Temperature (Test Set - First 6 months)', fontweight='bold')
ax2.set_ylabel('Temperature (°C)')
ax2.legend()
ax2.grid(True, alpha=0.3)
ax2.text(0.02, 0.95, f'R² = {r2:.3f} | MAE = {mae:.2f}°C',
         transform=ax2.transAxes, fontsize=10,
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

# Plot 3: Future 30-day forecast
ax3 = axes[2]
ax3.plot(future_dates, future_temps, color='#9b59b6', linewidth=2, marker='o', markersize=4, label='Forecast')
ax3.fill_between(future_dates, future_temps - 2, future_temps + 2, alpha=0.2, color='#9b59b6', label='±2°C range')
ax3.set_title('30-Day Temperature Forecast (Jan 2025)', fontweight='bold')
ax3.set_ylabel('Temperature (°C)')
ax3.set_xlabel('Date')
ax3.legend()
ax3.grid(True, alpha=0.3)

plt.tight_layout(rect=[0, 0, 1, 0.97])
plt.savefig('weather_analysis_output.png', dpi=150, bbox_inches='tight')
plt.show()
print("\n✅ Chart saved as 'weather_analysis_output.png'")
print("\n🎉 Project 1 Complete! Ready to upload to GitHub.")