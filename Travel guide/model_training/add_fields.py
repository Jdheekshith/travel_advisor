import pandas as pd
import numpy as np
import re

# Load dataset
df = pd.read_csv("datasets/Final_data.csv")  # Using forward slashes and relative path

def convert_ordinal_to_number(ordinal_string):
    # Remove any suffixes like 'st', 'nd', 'rd', 'th'
    number = re.match(r'(\d+)', ordinal_string)
    if number:
        return int(number.group(1))
    return 0

# Simulate AQI if not present
np.random.seed(42)
df['AQI'] = np.random.randint(50, 300, size=len(df))

# Function to simulate the crisis detection logic with separate columns
def detect_crises(row):
    temp = row['Temp']  # in Kelvin
    lai = row['LAI']
    prec = row['preci']
    week = convert_ordinal_to_number(str(row['week_of_outbreak']))
    
    # Simulated features (adjust if you have actual data)
    aqi = (1 / (lai + 0.01)) * 100  # crude AQI estimation
    humidity = prec * 1000  # simulated
    wind_speed = 2  # assume mild wind (m/s)
    pollen_index = lai  # simulate pollen index using LAI
    uv_index = (temp - 273) / 3  # simulated from temp
    temp_change = 12  # assume significant variation (if you don’t have day-to-day)

    # Initialize the crisis columns with 0
    row['heat_stroke'] = 0
    row['hypothermia'] = 0
    row['migraine'] = 0
    row['allergies'] = 0
    row['dehydration'] = 0
    row['skin_disease'] = 0
    row['sunburn_risk'] = 0
    row['respiratory_infection'] = 0
    row['joint_pain'] = 0
    row['stroke_risk'] = 0
    row['vertigo_risk'] = 0
    row['asthma'] = 0
    row['low_bp'] = 0
    row['cardiac_arrest'] = 0
    row['back_pain'] = 0
    row['paralysis_risk'] = 0
    row['pressure_problem'] = 0

    # ---- Health Crisis Conditions ----
    if temp > 310 and wind_speed < 3:
        row['heat_stroke'] = 1
    if temp < 283 and (wind_speed > 5 or prec > 0.3):
        row['hypothermia'] = 1
    if temp_change > 10 or humidity > 90 or aqi > 150:
        row['migraine'] = 1
    if pollen_index > 30:
        row['allergies'] = 1
    if temp > 308 and humidity < 30:
        row['dehydration'] = 1
    if temp > 305 and humidity > 75:
        row['skin_disease'] = 1
    if uv_index > 7:
        row['sunburn_risk'] = 1
    if temp < 285 and (prec > 0.3 or aqi > 200):
        row['respiratory_infection'] = 1
    if temp < 285 and humidity > 80:
        row['joint_pain'] = 1
    if temp_change > 10:
        row['stroke_risk'] = 1
    if lai > 60:  # high vegetation or hill assumption
        row['vertigo_risk'] = 1

    # ---- Additional Health Risks ----
    if aqi > 150 or lai < 10 or temp > 305:
        row['asthma'] = 1
    if temp > 308 and humidity > 80:
        row['low_bp'] = 1
    if abs(temp - 295) > 10 and aqi > 120:
        row['cardiac_arrest'] = 1
    if temp < 283 and humidity > 70:
        row['back_pain'] = 1
    if week >= 10:
        row['paralysis_risk'] = 1
    if humidity > 85 and temp > 300:
        row['pressure_problem'] = 1

    return row

# Apply to each row

df = df.apply(detect_crises, axis=1)

# Save updated CSV
df.to_csv("full_health_crisis_dataset.csv", index=False)
print("✅ Dataset with separate health crisis columns saved as 'full_health_crisis_dataset.csv'")
