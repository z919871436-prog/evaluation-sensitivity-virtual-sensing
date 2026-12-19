> Historical v1.0.0 scope. See the [current guide](../README.md) for the extension and its separate checks.

# Input boundary

No private or third-party raw measurements are included. The main registry records 24 E and 23 M families, source URL, target, predictors, cadence, expected selected source hash and task-view hash. Retrieve exact inputs from the original provider, then use the acquisition adapters. Preserve UTF-8 headers and USGS `00400` as text.

Private ancillary schema: timestamp (Unix seconds), temperature, humidity, light_intensity; the adapter selects its specified time interval and resamples to one-minute environmental records. Humidity is the target; temperature and relative light are predictors. These are not metrologically traceable reference measurements. No raw private access commitment is added here. Approved manuscript Data Availability conditions govern access.

The ancillary public sources have separate schemas in `src/legacy/common.py`; do not substitute their settings for the main-family experiment. Derived CSVs are aggregate analytical outputs, not raw window arrays or individual predictions. No model checkpoints, raw archives, pickle datasets or raw source records are packaged.
