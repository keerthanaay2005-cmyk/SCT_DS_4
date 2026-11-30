
# SKILLCRAFT TECHNOLOGY - TASK 04
# ROAD ACCIDENT DATA ANALYSIS

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tkinter as tk

from tkinter import filedialog

sns.set_theme(style="whitegrid")

print("ROAD ACCIDENT DATA ANALYSIS")
print("---------------------------")

# STEP 1: Select Dataset

root = tk.Tk()
root.withdraw()

file_path = filedialog.askopenfilename(
    title="Select Accident Dataset",
    filetypes=[("CSV Files", "*.csv")]
)

root.destroy()

if not file_path:
    print("No dataset selected!")
    raise SystemExit

# STEP 2: Identify Dataset Columns

def normalize(name):
    return "".join(
        char.lower() for char in str(name)
        if char.isalnum()
    )


try:
    header = pd.read_csv(file_path, nrows=0)
    columns = header.columns.tolist()

    print("\nDataset columns:")
    print(columns)

except Exception as e:
    print("Error reading dataset header:", e)
    raise SystemExit


def find_column(possible_names):

    column_map = {
        normalize(col): col for col in columns
    }

    for name in possible_names:
        key = normalize(name)

        if key in column_map:
            return column_map[key]

    return None


weather_col = find_column([
    "Weather_Condition",
    "Weather_Conditions",
    "Weather",
    "WeatherCondition"
])

road_col = find_column([
    "Road_Condition",
    "Road_Surface_Conditions",
    "Road_Surface_Condition",
    "RoadCondition",
    "Road_Surface"
])

time_col = find_column([
    "Start_Time",
    "Accident_Time",
    "Time",
    "Time_Of_Day",
    "Timestamp"
])

date_col = find_column([
    "Start_Date",
    "Accident_Date",
    "Date"
])

lat_col = find_column([
    "Start_Lat",
    "Start_Latitude",
    "Latitude",
    "Lat",
    "LATITUDE"
])

lon_col = find_column([
    "Start_Lng",
    "Start_Lon",
    "Start_Longitude",
    "Longitude",
    "Lon",
    "Lng"
])

severity_col = find_column([
    "Severity",
    "Accident_Severity"
])

print("\nDetected Columns:")
print("Weather:", weather_col)
print("Road:", road_col)
print("Time:", time_col)
print("Latitude:", lat_col)
print("Longitude:", lon_col)
print("Severity:", severity_col)


# STEP 3: Initialize Analysis Variables

total_records = 0

weather_counts = pd.Series(dtype="int64")
road_counts = pd.Series(dtype="int64")
severity_counts = pd.Series(dtype="int64")
hour_counts = pd.Series(dtype="int64")

location_samples = []

# STEP 4: Read Dataset in Smaller Chunks

print("\nLoading dataset in chunks...")

try:

    for chunk in pd.read_csv(
        file_path,
        chunksize=100000,
        low_memory=True,
        on_bad_lines="skip"
    ):

        total_records += len(chunk)

        print("Processed records:", total_records)

        # Weather Analysis

        if weather_col:

            counts = (
                chunk[weather_col]
                .fillna("Unknown")
                .astype(str)
                .value_counts()
            )

            weather_counts = weather_counts.add(
                counts, fill_value=0
            )

        # Road Condition Analysis

        if road_col:

            counts = (
                chunk[road_col]
                .fillna("Unknown")
                .astype(str)
                .value_counts()
            )

            road_counts = road_counts.add(
                counts, fill_value=0
            )

        # Severity Analysis

        if severity_col:

            counts = (
                chunk[severity_col]
                .fillna("Unknown")
                .astype(str)
                .value_counts()
            )

            severity_counts = severity_counts.add(
                counts, fill_value=0
            )

        # Time Analysis

        if time_col:

            accident_datetime = pd.to_datetime(
                chunk[time_col],
                errors="coerce"
            )

        elif date_col:

            accident_datetime = pd.to_datetime(
                chunk[date_col],
                errors="coerce"
            )

        else:
            accident_datetime = None

        if accident_datetime is not None:

            valid_times = accident_datetime.dropna()

            if not valid_times.empty:

                counts = valid_times.dt.hour.value_counts()

                hour_counts = hour_counts.add(
                    counts, fill_value=0
                )

        # Location Analysis

        if lat_col and lon_col:

            locations = chunk[[lat_col, lon_col]].copy()

            locations[lat_col] = pd.to_numeric(
                locations[lat_col], errors="coerce"
            )

            locations[lon_col] = pd.to_numeric(
                locations[lon_col], errors="coerce"
            )

            locations = locations.dropna()

            locations = locations[
                locations[lat_col].between(-90, 90)
                & locations[lon_col].between(-180, 180)
            ]

            if not locations.empty:

                locations = locations.sample(
                    n=min(5000, len(locations)),
                    random_state=42
                )

                location_samples.append(locations)

                # Limit memory usage

                if len(location_samples) > 10:

                    location_samples = [
                        pd.concat(location_samples)
                        .sample(n=50000, random_state=42)
                    ]

    print("\nDataset loaded and analyzed successfully!")

except Exception as e:

    print("\nError processing dataset:", e)
    raise SystemExit


# STEP 5: Weather Analysis

if not weather_counts.empty:

    weather_counts = weather_counts.sort_values(
        ascending=False
    ).head(10)

    print("\nAccidents by Weather Condition:")
    print(weather_counts)

    plt.figure(figsize=(10, 6))

    sns.barplot(
        x=weather_counts.values,
        y=weather_counts.index
    )

    plt.title("Accidents by Weather Condition")
    plt.xlabel("Number of Accidents")
    plt.ylabel("Weather Condition")
    plt.tight_layout()
    plt.show()

else:
    print("\nWeather column not found.")


# STEP 6: Road Condition Analysis

if not road_counts.empty:

    road_counts = road_counts.sort_values(
        ascending=False
    ).head(10)

    print("\nAccidents by Road Condition:")
    print(road_counts)

    plt.figure(figsize=(10, 6))

    sns.barplot(
        x=road_counts.values,
        y=road_counts.index
    )

    plt.title("Accidents by Road Condition")
    plt.xlabel("Number of Accidents")
    plt.ylabel("Road Condition")
    plt.tight_layout()
    plt.show()

else:
    print("\nRoad condition column not found.")


# STEP 7: Time Analysis

if not hour_counts.empty:

    hour_counts = hour_counts.sort_index()

    print("\nAccidents by Hour:")
    print(hour_counts)

    plt.figure(figsize=(11, 5))

    sns.barplot(
        x=hour_counts.index,
        y=hour_counts.values
    )

    plt.title("Accidents by Time of Day")
    plt.xlabel("Hour of Day")
    plt.ylabel("Number of Accidents")
    plt.xticks(range(24))
    plt.tight_layout()
    plt.show()

else:
    print("\nAccident time information not found.")


# STEP 8: Accident Severity Analysis

if not severity_counts.empty:

    severity_counts = severity_counts.sort_values(
        ascending=False
    )

    print("\nAccidents by Severity:")
    print(severity_counts)

    plt.figure(figsize=(8, 5))

    sns.barplot(
        x=severity_counts.index,
        y=severity_counts.values
    )

    plt.title("Accident Severity Analysis")
    plt.xlabel("Severity")
    plt.ylabel("Number of Accidents")
    plt.tight_layout()
    plt.show()

else:
    print("\nSeverity column not found.")


# STEP 9: Accident Hotspot Visualization

if location_samples:

    location_data = pd.concat(
        location_samples,
        ignore_index=True
    )

    location_data = location_data.drop_duplicates()

    print(
        "\nValid Accident Locations:",
        len(location_data)
    )

    plt.figure(figsize=(10, 7))

    plt.hexbin(
        location_data[lon_col],
        location_data[lat_col],
        gridsize=45,
        cmap="hot",
        mincnt=1
    )

    plt.colorbar(label="Accident Density")

    plt.title("Road Accident Hotspot Visualization")
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")

    plt.tight_layout()
    plt.show()

else:
    print("\nLatitude or Longitude columns not found or no valid locations.")


# STEP 10: Final Accident Analysis Summary

print("\n========== ACCIDENT ANALYSIS SUMMARY ==========")

print("Total Accident Records:", total_records)

if not weather_counts.empty:
    print(
        "Most Common Weather:",
        weather_counts.idxmax()
    )

if not road_counts.empty:
    print(
        "Most Common Road Condition:",
        road_counts.idxmax()
    )

if not hour_counts.empty:
    print(
        "Busiest Accident Hour:",
        int(hour_counts.idxmax())
    )

if not severity_counts.empty:
    print(
        "Most Common Accident Severity:",
        severity_counts.idxmax()
    )

print("\nTASK 04 COMPLETED SUCCESSFULLY!")
print("ROAD ACCIDENT DATA ANALYSIS FINISHED!")
