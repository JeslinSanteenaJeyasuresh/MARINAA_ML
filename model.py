import torch # Import PyTorch framework for building deep learning models
import torch.nn as nn # Import PyTorch neural network module for layers
import torch.nn.functional as F # Import PyTorch functional operations
from sklearn.ensemble import IsolationForest # Import IsolationForest for un-labeled anomaly detection
import numpy as np # Import numpy for matrix shape handling

# ---------------------------------------------------------
# 1. PyTorch GRU Model with Quantile Output
# ---------------------------------------------------------
class LakeMonitoringGRU(nn.Module):
    # Initialize the architecture of the neural network
    def __init__(self, input_dim=9, hidden_dim=64, num_layers=2, output_dim=6, num_quantiles=3):
        """
        Multivariate GRU for Lake Monitoring
        input_dim: Number of features feeding in (6 sensors + 3 time feats = 9)
        output_dim: Number of target vars (ph, tub, do, temp, tds, wl) = 6
        num_quantiles: 3 (lower 10%, median 50%, upper 90%)
        """
        # Call the parent class constructor to set up PyTorch hooks
        super(LakeMonitoringGRU, self).__init__()
        
        # Save structural dimensions as object properties for referencing
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.output_dim = output_dim
        self.num_quantiles = num_quantiles
        
        # Define the core Gated Recurrent Unit (GRU) RNN layer
        # Set batch_first=True so inputs are (batch, seq, feature)
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers, batch_first=True, dropout=0.2)
        
        # Define a fully connected dense layer connecting the GRU final hidden state to a wider transitional layer
        self.fc1 = nn.Linear(hidden_dim, 128)
        
        # Define a final dense layer that maps to exactly the number of targeted variables times distinct quantiles
        # Shape output = 6 vars * 3 quantiles = 18 nodes
        self.fc2 = nn.Linear(128, output_dim * num_quantiles)
        
        # Define a dropout layer to prevent overfitting in the dense layers
        self.dropout = nn.Dropout(0.2)

    # Define the forward tensor math propagation pass through the network
    def forward(self, x):
        # x shape: (batch_size, seq_length, input_dim) -> (batch, 144, 9)
        
        # Initialize hidden state h0 with zeros automatically matched to input batch device (CPU/GPU)
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(x.device)
        
        # Pass input sequence through the GRU. Returns output states and final hidden states.
        out, _ = self.gru(x, h0)
        
        # Extract the final timestep output for each batch sequence (index -1)
        out = out[:, -1, :]
        
        # Pass the extracted state through the first dense layer and apply ReLU activation function
        out = F.relu(self.fc1(out))
        
        # Apply dropout to randomly zero out neurons to regularize during training
        out = self.dropout(out)
        
        # Pass through the final output layer to project into our target dimension coordinate space
        out = self.fc2(out)
        
        # Reshape the output mathematically: [batch_size, 6 vars, 3 quantiles]
        out = out.view(-1, self.output_dim, self.num_quantiles)
        
        # Return the shaped prediction tensor
        return out


# ---------------------------------------------------------
# 2. Pinball Loss Function (for Quantile Regression)
# ---------------------------------------------------------
def pinball_loss(preds, target, quantiles=[0.1, 0.5, 0.9]):
    # Compute Pinball loss to train non-parametric confidence bands
    # preds: (batch_size, num_features, num_quantiles)
    # target: (batch_size, num_features)
    
    # Initialize the accumulating loss float tensor to 0
    total_loss = 0.0
    
    # Iterate dynamically over every distinct quantile index
    for i, q in enumerate(quantiles):
        # Extract the exact predicted bounds for this specific quantile across all targets
        q_pred = preds[:, :, i]
        
        # Calculate the raw error margin (target true minus predicted bound)
        err = target - q_pred
        
        # Apply the asymmetrical quantile penalty formula (L1 scaled loss)
        loss = torch.max((q - 1) * err, q * err)
        
        # Cumulatively mean the error and add it to our tracking total batch loss
        total_loss += torch.mean(loss)
        
    # Return the average loss divided gracefully by count to keep magnitudes consistent
    return total_loss / len(quantiles)


# ---------------------------------------------------------
# 3. Anomaly Detection Wrapper Class
# ---------------------------------------------------------
class LakeAnomalyDetector:
    # Initialize the Scikit-learn Isolation forest class
    def __init__(self, contamination=0.05):
        # Contamination defines the presumed percentage of anomalies (we injected ~5%)
        self.model = IsolationForest(contamination=contamination, random_state=42, n_jobs=-1)
        
        # Boolean tracking if we've locked in the tree splits yet
        self.is_fitted = False

    # Define training routine for tree splitting on normal baseline
    def fit(self, X_scaled_df, feature_cols):
        # Extract purely numpy float matrices from Pandas to train tree geometries
        X_train = X_scaled_df[feature_cols].values
        
        # Fit the forest density metrics using the provided background matrices
        self.model.fit(X_train)
        
        # Mark as successfully trained for subsequent inference
        self.is_fitted = True
        
        # Print status
        print("Isolation Forest trained successfully for anomaly detection.")

    # Define pure forward-pass un-labeled evaluation
    def predict(self, X_input):
        # Ensure we don't throw an error requesting anomaly statuses from a dummy detector
        if not self.is_fitted:
            raise ValueError("Anomaly Detector must be .fit() before .predict()")
            
        # Model returns -1 for outliers, and +1 for normal data points
        preds = self.model.predict(X_input)
        
        # Translate the -1/1 schema into standard robust ML binary 1/0 format (1 = anomaly, 0 = normal)
        return (preds == -1).astype(int)
