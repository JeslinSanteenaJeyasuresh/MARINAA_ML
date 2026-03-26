import pandas as pd # Import pandas library for data manipulation and analysis
import numpy as np # Import numpy library for numerical operations and random number generation
import random # Import random library for generating random probabilities and selections

# Print start message to console
print("Starting dataset augmentation process...")

# ---------------------------------------------------------
# 1. Load Existing Dataset (STRICT REQUIREMENT)
# ---------------------------------------------------------
# Load the original 2-year dataset provided by the user
df_original = pd.read_csv("lake_dataset_2years.csv")

# Convert the 'timestamp' column to a proper pandas datetime object for time-series extraction
df_original['timestamp'] = pd.to_datetime(df_original['timestamp'])

# Sort the dataset chronologically to ensure time-series consistency
df_original = df_original.sort_values(by='timestamp').reset_index(drop=True)

# ---------------------------------------------------------
# 2. Multi-Node Expansion
# ---------------------------------------------------------
# Define the 5 target nodes with their specific locations and offset multipliers
node_configs = {
    "node_1": {"lat": 12.9716, "lon": 77.5946, "desc": "center", "offset": 1.0}, # Base node, no multiplier offset
    "node_2": {"lat": 12.9800, "lon": 77.5946, "desc": "north", "offset": 1.05}, # North node, slight increase in values
    "node_3": {"lat": 12.9600, "lon": 77.5946, "desc": "south", "offset": 0.95}, # South node, slight decrease in values
    "node_4": {"lat": 12.9716, "lon": 77.6050, "desc": "east", "offset": 1.10}, # East node, moderate increase in values (e.g. closer to inlet)
    "node_5": {"lat": 12.9716, "lon": 77.5840, "desc": "west", "offset": 0.90}  # West node, moderate decrease in values
}

# Create an empty list to collect the individual node dataframes
expanded_dfs = []

# Loop over each defined node configuration
for node_id, config in node_configs.items():
    # Make a deep copy of the original dataframe to modify for this specific node
    df_copy = df_original.copy()
    
    # Assign the new node ID
    df_copy['node_id'] = node_id
    
    # Assign the corresponding latitude value
    df_copy['latitude'] = config["lat"]
    
    # Assign the corresponding longitude value
    df_copy['longitude'] = config["lon"]
    
    # Extract the offset multiplier for this specific node
    offset = config["offset"]
    
    # Generate random noise array for turbidity (between 0.9 and 1.1)
    noise_turbidity = np.random.uniform(0.9, 1.1, size=len(df_copy))
    
    # Generate random noise array for dissolved oxygen (between 0.9 and 1.1)
    noise_do = np.random.uniform(0.9, 1.1, size=len(df_copy))
    
    # Apply baseline offset and random noise to turbidity values
    df_copy['turbidity'] = df_copy['turbidity'] * offset * noise_turbidity
    
    # Apply baseline offset (inverse for DO, as more pollution means less DO) and random noise to DO values
    # We use (1/offset) so nodes with higher turbidity have lower DO
    df_copy['do'] = df_copy['do'] * (1 / (offset + 0.001)) * noise_do
    
    # Append the modified node dataframe to our collection list
    expanded_dfs.append(df_copy)

# Concatenate all node dataframes vertically into one massive multi-node dataframe
df = pd.concat(expanded_dfs, ignore_index=True)

# Re-sort the entire combined dataframe chronologically, then by node
df = df.sort_values(by=['timestamp', 'node_id']).reset_index(drop=True)

# ---------------------------------------------------------
# 3. Add Time-based Features (MANDATORY)
# ---------------------------------------------------------
# Extract the hour of the day (0-23) from the timestamp
df['hour'] = df['timestamp'].dt.hour

# Extract the day of the week (0-6, where 0 is Monday) from the timestamp
df['day_of_week'] = df['timestamp'].dt.dayofweek

# Extract the month of the year (1-12) from the timestamp
df['month'] = df['timestamp'].dt.month

# ---------------------------------------------------------
# 4. Realistic Seasonal and Daily Variations
# ---------------------------------------------------------
# Calculate the day of the year (1-365) to model annual cycles
day_of_year = df['timestamp'].dt.dayofyear

# Define seasonal cycle effect using a cosine wave (lowest in winter, highest in summer)
# Period is 365.25 days, shifted so summer hits peak values
seasonal_effect = np.cos(2 * np.pi * (day_of_year - 172) / 365.25)

# Calculate decimal hours for continuous daily cycle
decimal_hour = df['hour'] + df['timestamp'].dt.minute / 60.0

# Define daily cycle effect using sine wave (peaks in afternoon for temp, peaks in evening for DO)
# Period is 24 hours
daily_effect = np.sin(2 * np.pi * (decimal_hour - 6) / 24)

# Apply seasonal variation to temperature (up to +/- 5 degrees variation)
df['temperature'] += seasonal_effect * 5.0

# Apply daily variation to temperature (warmer in day, cooler at night, up to +/- 2 degrees)
df['temperature'] += daily_effect * 2.0

# Apply daily variation to DO (algae produces more oxygen during sunlight hours, up to +/- 1.5 mg/L)
df['do'] += daily_effect * 1.5

# Clip DO values to ensure they do not exceed physical limits (0 to 14) due to adjustments
df['do'] = np.clip(df['do'], 0, 14)

# Apply seasonal variation to water level (higher in monsoon months via inverse cosine, scaled)
df['water_level'] -= seasonal_effect * 0.5

# ---------------------------------------------------------
# 5. Fix WQI & Enhance Realism
# ---------------------------------------------------------
# Recalculate WQI properly based on DO, Turbidity, and pH to ensure realistic distributions
# Formula: Base score 100. Penalize for low DO. Penalize for high Turbidity. Penalize for aberrant pH.
# Base logic: Good DO (>6) adds points, High Turbidity subtracts points.
wqi_calc = 100.0 - (np.abs(df['ph'] - 7.5) * 10) - (df['turbidity'] * 0.1) + (df['do'] * 2)

# Normalize/Scale WQI to force it strictly into 0-100 range
wqi_calc = np.clip(wqi_calc, 0, 100)

# Sometimes, to enforce distributions, we explicitly assign WQI heavily correlated to DO
# We know the user rule: DANGER if DO < 4 or WQI < 50. And SAFE if DO >= 6 AND WQI >= 80.
# We will construct a WQI that mirrors that reality properly.
# Replace old 'wqi' column with our realistically calculated one
df['wqi'] = wqi_calc

# Define a function to evaluate the WQI status logically
def assign_wqi_status(val):
    # Rule for GOOD status: WQI above 80
    if val >= 80:
        return "GOOD"
    # Rule for MODERATE status: WQI between 50 and 80
    elif val >= 50:
        return "MODERATE"
    # Rule for POOR status: WQI below 50
    else:
        return "POOR"

# Apply the status assigner to map numerical WQI to categorical WQI status
df['wqi_status'] = df['wqi'].apply(assign_wqi_status)

# ---------------------------------------------------------
# 6. Inject Sensor Faults (5% target)
# ---------------------------------------------------------
# Initialize a new column 'sensor_health' defaulting to 'normal' for all rows
df['sensor_health'] = 'normal'

# Determine the number of faulty rows we need (5% of total dataset)
num_faults = int(0.05 * len(df))

# Randomly select indices across the dataset to inject faults into
fault_indices = np.random.choice(df.index, size=num_faults, replace=False)

# Define a targeted list of numeric columns that can experience sensor faults
sensor_cols = ['ph', 'turbidity', 'do', 'temperature', 'tds', 'water_level']

# Loop through each randomly selected index to apply a specific fault type
for idx in fault_indices:
    # Randomly select one column to inject the fault into
    col = random.choice(sensor_cols)
    
    # Randomly pick the type of fault: spike, drift, or stuck
    fault_type = random.choice(['spike', 'drift', 'stuck'])
    
    # If the fault is a spike anomaly
    if fault_type == 'spike':
        # Multiply the value massively by 5 or 0.1 to simulate a hardware spike
        df.at[idx, col] = df.at[idx, col] * random.choice([5.0, 0.1])
        # Mark sensor health as faulty
        df.at[idx, 'sensor_health'] = 'faulty'
        
    # If the fault is a drift anomaly (gradual bias error)
    elif fault_type == 'drift':
        # Add a constant offset bias randomly selected from a range
        df.at[idx, col] = df.at[idx, col] + np.random.uniform(-5.0, 5.0)
        # Mark sensor health as faulty
        df.at[idx, 'sensor_health'] = 'faulty'
        
    # If the fault is a stuck sensor anomaly
    elif fault_type == 'stuck':
        # Zero out the value entirely indicating the sensor is dead or locked
        df.at[idx, col] = 0.0
        # Mark sensor health as faulty
        df.at[idx, 'sensor_health'] = 'faulty'

# ---------------------------------------------------------
# 7. Apply Physical Constraints (VERY IMPORTANT - USER RULE)
# ---------------------------------------------------------
# As requested, mathematically enforce absolute physical clipping limits for realism
# Clip pH strictly between 6.0 and 9.0
df['ph'] = np.clip(df['ph'], 6.0, 9.0)

# Clip DO strictly between 0 and 14.0 mg/L
df['do'] = np.clip(df['do'], 0.0, 14.0)

# Clip Temperature strictly between 0 and 40.0 degrees Celsius
df['temperature'] = np.clip(df['temperature'], 0.0, 40.0)

# Clip Turbidity strictly between 0 and 1000.0 NTU
df['turbidity'] = np.clip(df['turbidity'], 0.0, 1000.0)

# Clip TDS strictly between 0 and 2000.0 ppm
df['tds'] = np.clip(df['tds'], 0.0, 2000.0)

# Water level based on observational bounds - keep between 0 and 10 meters realistically
df['water_level'] = np.clip(df['water_level'], 0.0, 10.0)

# ---------------------------------------------------------
# 8. Export Enhanced Multi-Node Dataset to CSV
# ---------------------------------------------------------
# Define the requested mandatory filename
output_filename = "lake_dataset_multinode.csv"

# Print status update
print(f"Exporting generated multi-node dataset to {output_filename}...")

# Export the entire processed dataframe to CSV without row indexes
df.to_csv(output_filename, index=False)

# Print final success confirmation
print("Dataset generation completed successfully.")
