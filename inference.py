"""
inference.py
============
Production-ready inference system for the Lake Monitoring ML Pipeline.

Loads trained GRU model, scaler, and Isolation Forest, extracts the most
recent 144-step window (24 hours) for a given node, runs quantile regression,
and returns a structured, API-ready JSON payload.

Usage:
    python inference.py                     # defaults to node_1
    python inference.py --node node_3       # specify a different node
"""

import json                                  # For serialising the final output to JSON
import argparse                              # For accepting command-line arguments
import warnings                              # For suppressing non-critical sklearn warnings
from datetime import datetime, timezone      # For generating the ISO 8601 UTC timestamp

import numpy as np                           # Numerical operations and array clipping
import pandas as pd                          # DataFrame operations for reading CSV data
import torch                                 # PyTorch inference engine
import joblib                                # Loading scikit-learn artefacts (scaler, forest)

# Import the model class definition so torch.load can reconstruct it correctly
from model import LakeMonitoringGRU, LakeAnomalyDetector

# Suppress sklearn version warnings that appear on artefact load
warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# CONFIGURATION — all tuneable constants in one place
# ---------------------------------------------------------------------------

# Paths to the serialised artefacts produced by train.py
MODEL_PATH      = "lake_gru_model.pth"
SCALER_PATH     = "dataset_scaler.pkl"
ANOMALY_PATH    = "isolation_forest.pkl"
DATASET_PATH    = "lake_dataset_multinode.csv"

# Feature columns the model was trained on (must match training order exactly)
FEATURE_COLS  = ["ph", "turbidity", "do", "temperature", "tds", "water_level",
                  "hour", "day_of_week", "month"]

# Target columns the model predicts (6 sensor values)
TARGET_COLS   = ["ph", "turbidity", "do", "temperature", "tds", "water_level"]

# Sliding window: 144 steps × 10-minute intervals = exactly 24 hours of history
SEQ_LENGTH = 144

# Model architecture dimensions — must match what was used during training
INPUT_DIM    = len(FEATURE_COLS)   # 9 features
OUTPUT_DIM   = len(TARGET_COLS)    # 6 targets
HIDDEN_DIM   = 64
NUM_LAYERS   = 2
NUM_QUANTILES = 3                   # lower (10%), median (50%), upper (90%)

# Hard physical limits for each sensor (used for output clipping)
PHYSICAL_LIMITS = {
    "ph":          (6.0,    9.0),
    "turbidity":   (0.0, 1000.0),
    "do":          (0.0,   14.0),
    "temperature": (0.0,   40.0),
    "tds":         (0.0, 2000.0),
    "water_level": (0.0,   10.0),
}


# ---------------------------------------------------------------------------
# STEP 1 — Load all trained artefacts from disk
# ---------------------------------------------------------------------------

def load_artefacts(device: torch.device) -> tuple:
    """
    Load the trained GRU model, MinMaxScaler, and Isolation Forest
    from their respective paths. Returns them as a tuple.
    """

    # --- Load the MinMaxScaler -------------------------------------------------
    # This was fitted only on training data; we use it to normalise inference inputs
    scaler = joblib.load(SCALER_PATH)

    # --- Load the Isolation Forest wrapper ------------------------------------
    # The wrapper class manages the is_fitted flag and the sklearn model inside it
    anomaly_detector = joblib.load(ANOMALY_PATH)

    # --- Reconstruct the GRU model skeleton -----------------------------------
    # We must instantiate first because load_state_dict() fills weights into an
    # existing architecture; it does NOT create the object from scratch
    model = LakeMonitoringGRU(
        input_dim=INPUT_DIM,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
        output_dim=OUTPUT_DIM,
        num_quantiles=NUM_QUANTILES,
    ).to(device)

    # Load the saved weight dictionary into the model skeleton
    state_dict = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(state_dict)

    # Switch to evaluation mode — disables dropout layers during inference
    model.eval()

    return model, scaler, anomaly_detector


# ---------------------------------------------------------------------------
# STEP 2 — Prepare the input window for a given node
# ---------------------------------------------------------------------------

def prepare_input_window(node_id: str, scaler) -> tuple:
    """
    Read the dataset, filter to the requested node, engineer time features,
    extract the most recent SEQ_LENGTH rows, and normalise them.

    Returns:
        input_tensor  — shape (1, 144, 9), ready for the GRU
        raw_window_df — the original (unscaled) 144-row DataFrame for later analysis
    """

    # Load the full multi-node dataset from disk
    df = pd.read_csv(DATASET_PATH)

    # Parse timestamp strings into proper datetime objects
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # Sort chronologically within the chosen node so the window is always contiguous
    node_df = (
        df[df["node_id"] == node_id]
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    # Validate that there is enough historical data to form a complete input window
    if len(node_df) < SEQ_LENGTH:
        raise ValueError(
            f"Node '{node_id}' has only {len(node_df)} rows; "
            f"need at least {SEQ_LENGTH} for a 24-hour window."
        )

    # Regenerate time features from the timestamp in case they are missing or stale
    node_df["hour"]        = node_df["timestamp"].dt.hour          # 0–23
    node_df["day_of_week"] = node_df["timestamp"].dt.dayofweek     # 0 = Monday
    node_df["month"]       = node_df["timestamp"].dt.month         # 1–12

    # Forward-fill then backward-fill any remaining NaN sensor readings
    node_df[FEATURE_COLS] = node_df[FEATURE_COLS].ffill().bfill()

    # Slice the most recent 144 rows (= last 24 hours of 10-minute data)
    window_df = node_df.tail(SEQ_LENGTH).reset_index(drop=True)

    # Apply physical-limit clipping BEFORE scaling so we never feed invalid values
    for col, (lo, hi) in PHYSICAL_LIMITS.items():
        if col in window_df.columns:
            window_df[col] = window_df[col].clip(lo, hi)

    # Normalise the window using the scaler that was fitted on training data only
    scaled_array = scaler.transform(window_df[FEATURE_COLS])   # shape: (144, 9)

    # Convert to a float32 numpy array (PyTorch default precision)
    scaled_array = scaled_array.astype(np.float32)

    # Add the batch dimension → (1, 144, 9) as the GRU expects batch-first input
    input_tensor = torch.tensor(scaled_array).unsqueeze(0)     # shape: (1, 144, 9)

    return input_tensor, window_df


# ---------------------------------------------------------------------------
# STEP 3 — Run model inference and decode quantile predictions
# ---------------------------------------------------------------------------

def run_gru_inference(input_tensor: torch.Tensor, model: LakeMonitoringGRU,
                      scaler, device: torch.device) -> dict:
    """
    Pass the input tensor through the trained GRU and decode the three
    quantile outputs back to physical sensor units.

    Returns a dict with keys 'lower', 'median', 'upper', each mapping
    TARGET_COLS to their clipped, human-readable float values.
    """

    # Move input tensor to the same device the model lives on (CPU or GPU)
    input_tensor = input_tensor.to(device)

    # Run a forward pass with gradient computation completely disabled
    # This prevents unnecessary memory allocation and speeds up inference
    with torch.no_grad():
        # Output shape: (1, output_dim=6, num_quantiles=3)
        raw_output = model(input_tensor)

    # Remove the batch dimension → shape becomes (6, 3)
    raw_output = raw_output.squeeze(0).cpu().numpy()   # (6 targets, 3 quantiles)

    # Split into the three quantile vectors; axis 1 = quantile index
    # Index 0 → 10th percentile (lower bound)
    # Index 1 → 50th percentile (median / point prediction)
    # Index 2 → 90th percentile (upper bound)
    pred_lower  = raw_output[:, 0]   # shape (6,)
    pred_median = raw_output[:, 1]   # shape (6,)
    pred_upper  = raw_output[:, 2]   # shape (6,)

    def decode_predictions(scaled_vec: np.ndarray) -> dict:
        """
        Inverse-transform one quantile vector from scaled space back to
        physical units, then clip every value to its physical limits.

        The scaler was fitted on 9 columns (6 sensor + 3 time).
        We pad with three zeros for the time features so the scaler shape matches,
        then discard those padded columns after inverse-transforming.
        """
        # Pad the 6-element sensor vector with three zeros for time columns
        padded = np.concatenate([scaled_vec, np.zeros(3)]).reshape(1, -1)

        # Inverse-transform restores physical sensor units
        restored = scaler.inverse_transform(padded)[0, :6]  # drop the padded cols

        # Build the result dict and clip every value to its physical range
        result = {}
        for i, col in enumerate(TARGET_COLS):
            lo, hi = PHYSICAL_LIMITS[col]
            result[col] = float(round(np.clip(restored[i], lo, hi), 4))

        return result

    return {
        "lower":  decode_predictions(pred_lower),
        "median": decode_predictions(pred_median),
        "upper":  decode_predictions(pred_upper),
    }


# ---------------------------------------------------------------------------
# STEP 4 — Compute derived metrics (WQI, classification, risk, trend, anomaly)
# ---------------------------------------------------------------------------

def compute_wqi(ph: float, turbidity: float, do_val: float) -> float:
    """
    Calculate the Water Quality Index using the agreed formula:
        WQI = 100 − (|pH − 7.5| × 10) − (turbidity × 0.1) + (DO × 2)
    Result is clamped to [0, 100].
    """
    wqi = 100.0 - (abs(ph - 7.5) * 10) - (turbidity * 0.1) + (do_val * 2)
    return float(round(np.clip(wqi, 0.0, 100.0), 2))


def classify_wqi(wqi: float) -> str:
    """Map a numeric WQI score to its categorical label."""
    if wqi >= 80:
        return "GOOD"
    elif wqi >= 50:
        return "MODERATE"
    else:
        return "POOR"


def classify_risk(do_val: float, wqi: float) -> tuple:
    """
    Apply scientific DO and WQI thresholds to determine the operational
    classification and risk level.

    Returns (classification, risk_level) both as strings.
    """
    if do_val < 2.0:
        # Severe oxygen depletion — critical threat to aquatic life
        return "CRITICAL", "HIGH"
    elif do_val < 4.0 or wqi < 50.0:
        # Hypoxic or very poor water quality — immediate action required
        return "DANGER", "HIGH"
    elif do_val < 6.0 or wqi < 80.0:
        # Sub-optimal conditions — monitoring and early intervention needed
        return "WARNING", "MEDIUM"
    else:
        # DO ≥ 6 mg/L AND WQI ≥ 80 — healthy, safe conditions
        return "SAFE", "LOW"


def detect_trend(window_df: pd.DataFrame) -> str:
    """
    Examines the last 10 DO readings in the input window to determine
    whether the lake conditions are improving, degrading, or stable.

    A mean slope >0.5 mg/L signals improvement; <−0.5 signals degradation.
    """
    # Use the last 10 dissolved-oxygen readings as the trend signal
    recent_do = window_df["do"].values[-10:]

    # Compute mean slope by comparing the later half to the earlier half
    first_half  = recent_do[:5].mean()
    second_half = recent_do[5:].mean()
    slope = second_half - first_half

    if slope > 0.5:
        return "improving"
    elif slope < -0.5:
        return "degrading"
    else:
        return "stable"


def detect_anomaly(anomaly_detector, scaled_last_row: np.ndarray) -> int:
    """
    Run the Isolation Forest on the most-recently scaled sensor reading.
    Returns 1 if anomalous, 0 if normal.
    """
    # anomaly_detector.predict() accepts a 2-D array of shape (n_samples, n_features)
    result = anomaly_detector.predict(scaled_last_row.reshape(1, -1))
    return int(result[0])   # already converted to 0/1 inside the wrapper class


# ---------------------------------------------------------------------------
# STEP 5 — Build the final structured JSON payload
# ---------------------------------------------------------------------------

def build_output_payload(node_id: str, quantiles: dict, window_df: pd.DataFrame,
                         anomaly_detector, scaler) -> dict:
    """
    Assembles every derived metric into the strictly specified output format
    and returns a native Python dict (which json.dumps will serialise).
    """

    # Use the median (50th percentile) as the primary point prediction
    median = quantiles["median"]

    # ---- WQI ----------------------------------------------------------------
    wqi       = compute_wqi(median["ph"], median["turbidity"], median["do"])
    wqi_status = classify_wqi(wqi)

    # ---- Risk classification ------------------------------------------------
    classification, risk_level = classify_risk(median["do"], wqi)

    # ---- Trend from last 10 DO values in the window -------------------------
    trend = detect_trend(window_df)

    # ---- Early warning flag -------------------------------------------------
    # True whenever predicted DO is below the safe minimum threshold of 6 mg/L
    do_drop_below_safe = median["do"] < 6.0

    # ---- Anomaly detection on the final (most recent) row ------------------
    # Re-scale the last window row to match what the Isolation Forest was trained on
    last_row_df = window_df[FEATURE_COLS].iloc[[-1]]
    scaled_last_row = scaler.transform(last_row_df)[0]   # shape (9,)
    anomaly_flag = detect_anomaly(anomaly_detector, scaled_last_row)

    # ---- Sensor health label ------------------------------------------------
    # Propagate the raw label from the most recent data row if present
    sensor_health = "normal"
    if "sensor_health" in window_df.columns:
        sensor_health = str(window_df["sensor_health"].iloc[-1])

    # ---- Assemble the full output dict --------------------------------------
    payload = {
        "timestamp":              datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "node_id":                node_id,
        "forecast_horizon_hours": 24,

        "predictions": {
            "ph":          median["ph"],
            "turbidity":   median["turbidity"],
            "do":          median["do"],
            "temperature": median["temperature"],
            "tds":         median["tds"],
            "water_level": median["water_level"],
        },

        "wqi":        wqi,
        "wqi_status": wqi_status,

        "classification": classification,
        "risk_level":     risk_level,

        "anomaly": anomaly_flag,
        "trend":   trend,

        "risk": {
            "do_drop_below_safe": do_drop_below_safe,
        },

        "confidence": {
            "lower":  quantiles["lower"],
            "median": quantiles["median"],
            "upper":  quantiles["upper"],
        },

        "sensor_health": sensor_health,
    }

    return payload


# ---------------------------------------------------------------------------
# MAIN EXECUTION BLOCK
# ---------------------------------------------------------------------------

def main():
    """
    Entry point: parse arguments, orchestrate all pipeline steps, and
    print the final JSON result to stdout.
    """

    # Parse optional --node argument (defaults to 'node_1')
    parser = argparse.ArgumentParser(description="Lake Monitoring Inference Engine")
    parser.add_argument(
        "--node",
        type=str,
        default="node_1",
        help="Node ID to run inference on (e.g. node_1, node_2, node_3)",
    )
    args = parser.parse_args()
    node_id = args.node

    # Determine compute device: use GPU if available, otherwise fall back to CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Running inference on device: {device}")
    print(f"[INFO] Target node: {node_id}")

    # --- Step 1: Load artefacts from disk ------------------------------------
    print("[INFO] Loading trained model, scaler and anomaly detector...")
    model, scaler, anomaly_detector = load_artefacts(device)

    # --- Step 2: Prepare the 144-step input window ---------------------------
    print(f"[INFO] Extracting last {SEQ_LENGTH} steps (24 h) for {node_id}...")
    input_tensor, window_df = prepare_input_window(node_id, scaler)

    # --- Step 3: Run GRU inference and decode all three quantiles ------------
    print("[INFO] Running GRU forward pass (quantile regression)...")
    quantiles = run_gru_inference(input_tensor, model, scaler, device)

    # --- Step 4 & 5: Compute derived metrics and build output payload --------
    print("[INFO] Computing WQI, risk classification, trend, anomaly...")
    payload = build_output_payload(node_id, quantiles, window_df, anomaly_detector, scaler)

    # --- Print the final JSON result to stdout --------------------------------
    print("\n" + "=" * 60)
    print("LAKE MONITORING INFERENCE RESULT")
    print("=" * 60)
    print(json.dumps(payload, indent=4))


if __name__ == "__main__":
    main()