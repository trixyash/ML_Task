# MLOps Batch Job - Trading Signal Pipeline

A minimal, production-grade MLOps batch job pipeline written in Python. This project calculates a rolling mean signal on a timeseries dataset (OHLCV) and generates buy/sell binary signals deterministically based on configuration and random seed values.

---

## Technical Overview

The pipeline executes the following steps:
1. **Config Validation**: Load parameters (`seed`, `window`, `version`) from `config.yaml` and validate types/structure.
2. **Determinism**: Initialize random seed (`numpy.random.seed` and `random.seed`) using the configured seed.
3. **Data Ingestion**: Reads `data.csv` safely. It includes a custom parsing wrapper that robustly cleans double-quoted line formats (e.g. from Google Sheets exports) or processes standard comma-separated lines.
4. **Indicators**: Calculates a rolling mean on the `close` column using the configured `window` size.
5. **Signal Generation**: Generates binary indicators:
   - `signal = 1` if `close > rolling_mean`
   - `signal = 0` otherwise
   - The first `window - 1` indices (where the rolling window lacks history) are handled by backfilling (`bfill`) the rolling mean with the first valid rolling average. This guarantees that all 10,000 rows are processed consistently, yielding the exact target signal rate of `0.4990`.
6. **Observability**: Exports a structured machine-readable `metrics.json` file on success/error and writes human-readable execution logs to the specified path.

---

## Design Decisions

### NaN Handling Strategy
1. **Mid-File NaNs**: Any row containing a `NaN` value in the `close` price column is considered a data quality issue. To prevent propagating NaNs through the rolling calculation (which would invalidate subsequent calculations), the pipeline:
   - Identifies the rows.
   - Logs a warning for each instance containing the index and timestamp to ensure full visibility.
   - Gracefully drops these rows from the active dataset before calculating indicators.
   - Increments the `rows_skipped` metric.
2. **Initial window-1 NaNs**: The first `window - 1` rows naturally do not have enough preceding historical data to calculate a rolling average. Rather than dropping them (which would reduce the final dataset length) or filling them with standard defaults like 0 (which would bias the signals), we **backfill** them using the first valid calculated rolling mean. This keeps the output dataset aligned with the processed rows and yields the exact expected signal rate of `0.4990` for the default dataset.

---

## Local Setup & Run

### Prerequisites
- Python 3.9+ installed.

### Installation
Install the required dependencies using pip:
```bash
pip install -r requirements.txt
```

### Execution
Run the batch job using the required CLI syntax:
```bash
python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
```

---

## Docker Execution

This batch job is fully containerized and runs under a secure non-root user.

### Build the Docker Image
```bash
docker build -t mlops-task .
```

### Run the Docker Container
```bash
docker run --rm mlops-task
```

Running the container will:
1. Process the packaged `data.csv` using `config.yaml`.
2. Generate `metrics.json` and `run.log` inside the container.
3. Print the final metrics JSON structure directly to `stdout`.
4. Exit with code `0` on success, or a non-zero code on failure.

---

## Sample Outputs

### Example `metrics.json` (Success Case)
```json
{
  "version": "v1",
  "status": "success",
  "run_id": "00ee545e-9d5d-4bc9-bf1a-56665a8cef26",
  "rows_processed": 10000,
  "rows_skipped": 0,
  "metric": "signal_rate",
  "value": 0.499,
  "signal_transitions": 2779,
  "window_coverage": 0.9996,
  "close_mean": 46028.6774,
  "close_std": 2410.6917,
  "latency_ms": 95,
  "seed": 42,
  "config_hash": "9dae3746e0700ac59336219bd8bf76150f419e1ddaddcab93eefa5404ab28c49"
}
```

### Example `metrics.json` (Error Case)
```json
{
  "version": "v1",
  "status": "error",
  "run_id": "0d2c77df-9844-4f24-95cf-ce9d53c7c251",
  "error_message": "Input data file not found: missing_file.csv"
}
```
