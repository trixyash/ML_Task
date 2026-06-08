import argparse
import os
import sys
import time
import json
import logging
import random
import io
import uuid
import hashlib
import numpy as np
import pandas as pd
import yaml

class RunIdFilter(logging.Filter):
    """Filter to inject run_id dynamically into all log lines."""
    def __init__(self, run_id):
        super().__init__()
        self.run_id = run_id
        
    def filter(self, record):
        record.run_id = self.run_id
        return True

def setup_logging(log_file, run_id):
    """Configure logging with a file handler and a stream handler, embedding run_id."""
    log_dir = os.path.dirname(log_file)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
        
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    
    file_handler = logging.FileHandler(log_file, mode='a', encoding='utf-8')
    stream_handler = logging.StreamHandler(sys.stdout)
    
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - [RunID: %(run_id)s] - %(message)s')
    file_handler.setFormatter(formatter)
    stream_handler.setFormatter(formatter)
    
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    
    run_id_filter = RunIdFilter(run_id)
    logger.addFilter(run_id_filter)

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="MLOps batch job signal pipeline")
    parser.add_argument("--input", required=True, help="Path to input CSV data")
    parser.add_argument("--config", required=True, help="Path to config YAML")
    parser.add_argument("--output", required=True, help="Path to metrics JSON output")
    parser.add_argument("--log-file", required=True, help="Path to log file output")
    return parser.parse_args()

def load_config(config_path):
    """Load config from YAML file and compute its SHA-256 hash."""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
        
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
    except Exception as e:
        raise ValueError(f"Invalid YAML format in config file: {e}")
        
    if not isinstance(config, dict):
        raise ValueError("Config format invalid: root must be a YAML dictionary")
        
    for req_key in ['seed', 'window', 'version']:
        if req_key not in config:
            raise KeyError(f"Missing required config field: '{req_key}'")
            
    # Compute SHA-256 hash of the config content using a canonical JSON representation
    config_json = json.dumps(config, sort_keys=True)
    config_hash = hashlib.sha256(config_json.encode('utf-8')).hexdigest()
    
    return config, config_hash

def load_and_validate_data(input_path, window):
    """Load, clean, validate CSV format and handle mid-file NaNs gracefully."""
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input data file not found: {input_path}")
        
    if os.path.getsize(input_path) == 0:
        raise ValueError(f"Input data file is empty: {input_path}")
        
    # Read the file and clean quoted lines (spreadsheet export format helper)
    cleaned_lines = []
    with open(input_path, 'r', encoding='utf-8') as f:
        for line in f:
            line_str = line.strip()
            if line_str.startswith('"') and line_str.endswith('"'):
                line_str = line_str[1:-1]
            if line_str:
                cleaned_lines.append(line_str)
                
    if not cleaned_lines:
        raise ValueError("Input data file contains no valid rows or is empty after cleaning")
        
    try:
        df = pd.read_csv(io.StringIO("\n".join(cleaned_lines)))
    except Exception as e:
        raise ValueError(f"Invalid CSV format: {e}")
        
    if 'close' not in df.columns:
        raise KeyError("Missing required column 'close' in input dataset")
        
    # Extract rows with NaN close price for validation and logging
    nan_mask = df['close'].isna()
    nan_rows = df[nan_mask]
    rows_skipped = len(nan_rows)
    
    for idx, row in nan_rows.iterrows():
        timestamp = row.get('timestamp', f"Index {idx}")
        logging.warning(f"Skipping row at index {idx} (timestamp: {timestamp}) due to NaN close price.")
        
    # Filter out NaNs
    df_clean = df.dropna(subset=['close']).copy()
    rows_processed = len(df_clean)
    
    if rows_processed < window:
        raise ValueError(f"Dataset has only {rows_processed} valid rows, which is less than the window size {window}")
        
    return df_clean, rows_skipped

def compute_signals(df, window):
    """Compute rolling mean, signal, signal transitions, and window coverage."""
    close_series = df['close'].astype(float)
    
    # Compute raw rolling mean to calculate valid window coverage
    rolling_mean_raw = close_series.rolling(window=window).mean()
    window_coverage = float(rolling_mean_raw.notna().mean())
    
    # Handle the first window-1 rows: backfill to handle NaNs consistently and match metrics
    df['rolling_mean'] = rolling_mean_raw.bfill()
    
    # Generate binary signals
    df['signal'] = (close_series > df['rolling_mean']).astype(int)
    
    # Calculate transitions
    signal_transitions = int(df['signal'].diff().abs().sum())
    
    return df, window_coverage, signal_transitions

def write_metrics(output_path, version, status, run_id, extra_data=None):
    """Write structured JSON output representing execution metrics or error status."""
    if not output_path:
        return
        
    metrics = {
        "version": version,
        "status": status,
        "run_id": run_id
    }
    if status == "success":
        metrics.update(extra_data)
    else:
        metrics["error_message"] = extra_data
        
    try:
        # Ensure parent directory exists before writing
        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            
        with open(output_path, 'w') as f:
            json.dump(metrics, f, indent=2)
    except Exception as e:
        print(f"Failed to write metrics to {output_path}: {e}", file=sys.stderr)

def main():
    start_time = time.perf_counter()
    run_id = str(uuid.uuid4())
    output_path = None
    config_version = "unknown"
    
    # Try to scan output path and config version from arguments early to handle CLI errors gracefully
    try:
        for i in range(len(sys.argv) - 1):
            if sys.argv[i] == '--output':
                output_path = sys.argv[i+1]
            elif sys.argv[i] == '--config':
                cfg_path = sys.argv[i+1]
                if os.path.exists(cfg_path):
                    with open(cfg_path, 'r') as f:
                        cfg = yaml.safe_load(f)
                        if isinstance(cfg, dict) and 'version' in cfg:
                            config_version = str(cfg['version'])
    except Exception:
        pass

    try:
        # 1. Parse arguments
        try:
            args = parse_args()
            output_path = args.output
        except Exception as e:
            raise ValueError(f"CLI Argument Parsing Error: {e}")
            
        # 2. Setup logging
        setup_logging(args.log_file, run_id)
        logging.info("Batch job started.")
        
        # 3. Load & Validate config
        logging.info(f"Loading config from: {args.config}")
        config, config_hash = load_config(args.config)
        config_version = str(config['version'])
        seed = config['seed']
        window = config['window']
        
        if not isinstance(seed, (int, float)):
            raise ValueError("Config field 'seed' must be a number")
        if not isinstance(window, int) or window <= 0:
            raise ValueError("Config field 'window' must be a positive integer")
            
        logging.info(f"Config loaded and validated successfully (Hash: {config_hash}): seed={seed}, window={window}, version={config_version}")
        
        # 4. Set Seed
        random.seed(int(seed))
        np.random.seed(int(seed))
        logging.info(f"Random seeds set to: {seed}")
        
        # 5. Load & Validate data
        logging.info(f"Loading dataset from: {args.input}")
        df, rows_skipped = load_and_validate_data(args.input, window)
        rows_processed = len(df)
        logging.info(f"Dataset loaded successfully. Rows loaded: {rows_processed + rows_skipped}, Rows skipped: {rows_skipped}, Rows processed: {rows_processed}")
        
        # 6. Signal processing
        logging.info("Computing rolling mean and signals...")
        df, window_coverage, signal_transitions = compute_signals(df, window)
        
        # 7. Additional calculations
        close_mean = float(df['close'].mean())
        close_std = float(df['close'].std()) if len(df) > 1 else 0.0
        
        # 8. Timing & Metrics export
        end_time = time.perf_counter()
        latency_ms = int((end_time - start_time) * 1000)
        signal_rate = float(df['signal'].mean())
        
        metrics_data = {
            "rows_processed": rows_processed,
            "rows_skipped": rows_skipped,
            "metric": "signal_rate",
            "value": round(signal_rate, 4),
            "signal_transitions": signal_transitions,
            "window_coverage": round(window_coverage, 4),
            "close_mean": round(close_mean, 4),
            "close_std": round(close_std, 4),
            "latency_ms": latency_ms,
            "seed": seed,
            "config_hash": config_hash
        }
        
        # Write success metrics JSON
        write_metrics(output_path, config_version, "success", run_id, metrics_data)
        
        logging.info("Job completed successfully.")
        logging.info(f"Metrics Summary:")
        logging.info(f"  Rows Processed: {rows_processed}")
        logging.info(f"  Rows Skipped: {rows_skipped}")
        logging.info(f"  Signal Rate: {signal_rate:.4f}")
        logging.info(f"  Signal Transitions: {signal_transitions}")
        logging.info(f"  Window Coverage: {window_coverage:.4f}")
        logging.info(f"  Close Mean: {close_mean:.4f}")
        logging.info(f"  Close Std: {close_std:.4f}")
        logging.info(f"  Latency: {latency_ms} ms")
        logging.info(f"  Config Hash: {config_hash}")
        logging.info("Job ended with status: success")
        
        # Print metrics JSON to stdout
        print(json.dumps({
            "version": config_version,
            "status": "success",
            "run_id": run_id,
            **metrics_data
        }, indent=2))
        
        sys.exit(0)
        
    except Exception as e:
        error_msg = str(e)
        if logging.getLogger().hasHandlers():
            logging.error(f"Job failed: {error_msg}", exc_info=True)
            logging.info("Job ended with status: error")
        else:
            print(f"Error occurred before logger setup: {error_msg}", file=sys.stderr)
            
        # Write error metrics JSON
        write_metrics(output_path or "metrics.json", config_version, "error", run_id, error_msg)
        
        # Print error metrics to stdout
        print(json.dumps({
            "version": config_version,
            "status": "error",
            "run_id": run_id,
            "error_message": error_msg
        }, indent=2))
        
        sys.exit(1)

if __name__ == "__main__":
    main()
