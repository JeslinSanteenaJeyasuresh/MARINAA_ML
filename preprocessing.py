import pandas as pd # Import pandas for data manipulation
import numpy as np # Import numpy for numerical and array operations
from sklearn.preprocessing import MinMaxScaler # Import MinMaxScaler to scale features between 0 and 1
import torch # Import PyTorch for tensor creation
from torch.utils.data import Dataset # Import PyTorch Dataset base class

# ---------------------------------------------------------
# 1. Dataset Preprocessing Pipeline
# ---------------------------------------------------------
def preprocess_data(file_path):
    # Print status indicating we are starting to load and preprocess the dataset
    print(f"Loading and preprocessing dataset from {file_path}...")
    
    # Read the combined multi-node dataset into a pandas dataframe
    df = pd.read_csv(file_path)
    
    # Convert timestamp back to datetime format as CSV loading reads it as text
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    # Ensure data is sorted strictly by node_id first, then by chronological time
    df = df.sort_values(by=['node_id', 'timestamp']).reset_index(drop=True)
    
    # Forward fill any missing sensor readings to avoid losing records
    df = df.ffill()
    # Backward fill to catch any remaining NaNs at the absolute beginning
    df = df.bfill()
    
    # Define the precise numerical features we want our ML model to learn from and predict
    numerical_features = ['ph', 'turbidity', 'do', 'temperature', 'tds', 'water_level']
    
    # Define time-based engineered features to capture temporal cyclicity
    time_features = ['hour', 'day_of_week', 'month']
    
    # Define categorical/string features to ignore or encode later
    metadata_cols = ['timestamp', 'node_id', 'wqi', 'wqi_status', 'sensor_health', 'anomaly', 'trend', 'do_risk', 'turbidity_spike']
    
    # Extract only the numerical columns for scaling
    feature_df = df[numerical_features + time_features]
    
    # Initialize our MinMaxScaler to normalize inputs to [0, 1] range which helps GRU converge
    scaler = MinMaxScaler()
    
    # Extract the names of the columns being scaled to rebuild the dataframe later
    col_names = feature_df.columns
    
    # ---------------------------------------------------------
    # 2. Time-Based Splitting (70% Train, 15% Val, 15% Test) -> STRICT RULE
    # ---------------------------------------------------------
    # Get the total number of unique timestamps to perform chronological splitting
    unique_times = df['timestamp'].sort_values().unique()
    total_time_steps = len(unique_times)
    
    # Calculate index boundary for training set (70% chronologically)
    train_split_idx = int(0.70 * total_time_steps)
    
    # Calculate index boundary for validation set (next 15% chronologically)
    val_split_idx = int(0.85 * total_time_steps)
    
    # Get the actual datetime values that act as our cutoff points
    train_end_time = unique_times[train_split_idx]
    val_end_time = unique_times[val_split_idx]
    
    # Create masks to identify train, val, and test partitions
    train_mask = df['timestamp'] <= train_end_time
    val_mask = (df['timestamp'] > train_end_time) & (df['timestamp'] <= val_end_time)
    test_mask = df['timestamp'] > val_end_time
    
    # Fit the scaler ONLY on the training data to prevent data leakage from the future
    scaler.fit(feature_df[train_mask])
    
    # Apply the fitted scaler to transform the entire dataset
    scaled_data = scaler.transform(feature_df)
    
    # Reconstruct the scaled data back into a pandas DataFrame using original column names
    scaled_df = pd.DataFrame(scaled_data, columns=col_names)
    
    # Append the unscaled metadata back to the dataframe for later metric computing
    for col in metadata_cols:
        # Check if the metadata column actually exists before copying it over
        if col in df.columns:
            scaled_df[col] = df[col].values
            
    # Print completion of preprocessing step
    print("Preprocessing completed.")
    
    # Return the scaled dataframe, the masks, and the scaler (needed for inverse transform later)
    return scaled_df, train_mask, val_mask, test_mask, scaler, numerical_features


# ---------------------------------------------------------
# 3. PyTorch Sliding Window Dataset
# ---------------------------------------------------------
class LakeMonitoringDataset(Dataset):
    def __init__(self, data_df, feature_cols, target_cols, seq_length=144, horizon=144, node_col='node_id'):
        """
        Custom PyTorch map-style dataset for multivariate time series forecasting.
        seq_length: Number of past timesteps to feed the model (144 = 24 hours at 10-min intervals)
        horizon: Step step to predict in the future. (144 = exactly T+24h)
        """
        # Store configurations globally in the instance
        self.seq_length = seq_length
        self.horizon = horizon
        self.feature_cols = feature_cols
        self.target_cols = target_cols
        
        # Initialize arrays to hold out mapped input and output sequences
        self.X = []
        self.y = []
        
        # Get unique nodes to iterate through linearly
        nodes = data_df[node_col].unique()
        
        # Loop through each node independently so we don't mix time series across distinct locations
        for node in nodes:
            # Extract just this specific node's data
            node_data = data_df[data_df[node_col] == node].copy()
            
            # Reset index to allow clean integer indexing inside this node
            node_data = node_data.reset_index(drop=True)
            
            # Extract features as pure numpy arrays for speed
            features = node_data[feature_cols].values
            
            # Extract targets as pure numpy arrays for speed
            targets = node_data[target_cols].values
            
            # Get the total number of rows available for this node
            num_rows = len(node_data)
            
            # Iterate through the array to build [input_window] -> [target] pairs
            # We stop when there isn't enough data left to form a future horizon point
            for i in range(num_rows - seq_length - horizon + 1):
                # The input sequence is from index i to i + seq_length
                window_x = features[i : i + seq_length]
                
                # The output target is exactly at index i + seq_length + horizon - 1 (a point prediction T+24h)
                target_y = targets[i + seq_length + horizon - 1]
                
                # Append arrays to instance lists
                self.X.append(window_x)
                self.y.append(target_y)
                
        # Convert the python list of arrays into massive continuous numpy arrays
        self.X = np.array(self.X, dtype=np.float32)
        self.y = np.array(self.y, dtype=np.float32)

    def __len__(self):
        # Return the total number of window-target pairs available
        return len(self.X)

    def __getitem__(self, idx):
        # Retrieve the PyTorch tensor of the input sequence
        x_tensor = torch.tensor(self.X[idx], dtype=torch.float32)
        
        # Retrieve the PyTorch tensor of the target output
        y_tensor = torch.tensor(self.y[idx], dtype=torch.float32)
        
        # Return the pair required for forward pass and loss calculation
        return x_tensor, y_tensor
