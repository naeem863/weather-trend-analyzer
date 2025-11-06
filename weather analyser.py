import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt

df = pd.read_csv("weather_data.csv")

df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
df['Temperature'] = df['Temperature'].interpolate()
df['Rainfall'] = df['Rainfall'].fillna(0)
df.drop_duplicates(inplace=True)
df.dropna(inplace=True)

df['Month'] = df['Date'].dt.to_period('M')

avg_temp_month = df.groupby("Month")["Temperature"].mean()
hottest_day = df.loc[df['Temperature'].idxmax()]
coldest_day = df.loc[df['Temperature'].idxmin()]
rainfall_month = df.groupby("Month")["Rainfall"].sum()

temps = np.array(df['Temperature'])
temp_variance = np.var(temps)
df['Rolling_Avg_Temp'] = df['Temperature'].rolling(window=7).mean()

threshold = np.std(temps) * 2
df['Temp_Anomaly'] = np.where(abs(df['Temperature'] - np.mean(temps)) > threshold, "Yes", "No")

print("\n Average Temperature Per Month:")
for month, avg_temp in avg_temp_month.items():
    print(f"{month}: {avg_temp:.2f} °C")

charts_folder = "weather_charts"
os.makedirs(charts_folder, exist_ok=True)

plt.figure(figsize=(10,5))
plt.plot(df['Date'], df['Temperature'], label="Daily Temp")
plt.plot(df['Date'], df['Rolling_Avg_Temp'], linestyle='--', label="Rolling Avg")
plt.title("Temperature Trend Over Time")
plt.xlabel("Date")
plt.ylabel("Temperature (°C)")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(charts_folder, "temperature_trend.png"))
plt.close()

plt.figure(figsize=(9,5))
rainfall_month.plot(kind='bar')
plt.title("Monthly Rainfall Trend")
plt.xlabel("Month")
plt.ylabel("Rainfall (mm)")
plt.tight_layout()
plt.savefig(os.path.join(charts_folder, "rainfall_by_month.png"))
plt.close()

df.to_csv("cleaned_weather_data.csv", index=False)

summary_df = pd.DataFrame({
    "Metric": ["Hottest Day", "Coldest Day", "Temperature Variance"],
    "Date": [hottest_day["Date"], coldest_day["Date"], "N/A"],
    "Value": [hottest_day["Temperature"], coldest_day["Temperature"], temp_variance]
})

summary_df.to_csv("weather_summary.csv", index=False)

print("\n Weather Analysis Completed!")
print(" Cleaned data saved: cleaned_weather_data.csv")
print(" Summary saved: weather_summary.csv")
print(" Charts saved inside 'weather_charts' folder")
