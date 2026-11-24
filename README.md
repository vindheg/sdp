# Risk-Aware Adaptive Data Placement and Replication for Heterogeneous Distributed Storage 

A distributed file storage system that uses **ML-driven placement** to decide which storage node a file should be placed on. It monitors node health in real time, computes per-node **risk scores**, adaptively adjusts the **replication factor**, and performs **proactive migrations** to move data away from risky nodes before they fail.

---

## Project Structure

| File / Folder | Description |
|---|---|
| **`app.py`** | Flask web server and REST API. Serves the dashboard UI, handles file upload / download / delete, and exposes JSON API endpoints for node status, placement logs, risk scores, migrations, chart data, and data export. This is the **main entry point** to run the application. |
| **`coordinator.py`** | Core coordinator logic. Manages the cluster of storage nodes — monitors their health every 5 seconds, computes a weighted risk score (latency, CPU, memory, storage, heartbeat misses), selects the best node via the ML model, decides the adaptive replication factor, performs reactive recovery when a node dies, and triggers proactive migration when a node's risk exceeds a critical threshold (`THETA_CRITICAL = 0.35`). |
| **`coordinator_backup.py`** | Backup / earlier version of the coordinator with different tuning parameters (`THETA_CRITICAL = 0.7`, `R_MIN = 2`, `R_MAX = 4`). Kept as a reference; not used by the app at runtime. |
| **`ml_model.py`** | Machine learning placement model. Trains a **Gradient Boosting Regressor** (scikit-learn) on 6 features — latency, CPU load, storage used %, free storage, file size, and risk score — to predict a placement quality score (lower = better). Saves/loads the trained model as a `.pkl` file. Also runnable standalone to train the model and see test predictions. |
| **`generate_graphs.py`** | Graph generation script. Reads `placement_data.json` and produces 6 publication-quality PNG charts using matplotlib: placement distribution, latency over time, feature importance, placement quality over time, node metrics comparison, and file-size vs. quality scatter plot. |
| **`placement_data.json`** | Sample exported data containing 10 placement records, ML training metrics, and node snapshots. Used as input by `generate_graphs.py`. |
| **`placement_model.pkl`** | Pre-trained scikit-learn model (Gradient Boosting Regressor) serialized with pickle. Loaded automatically by `ml_model.py` at startup so the model doesn't need to be retrained every time. |
| **`templates/dashboard.html`** | Jinja2 HTML template for the web dashboard. Displays live node status with risk indicators, an upload form, Chart.js-powered analytics (node metrics, placement distribution, latency timeline, feature importance), recent placement decisions, proactive migration log, stored files list, and a data export button. Auto-refreshes every 5 seconds. |
| **`graph_*.png`** | Pre-generated chart images (6 total) produced by `generate_graphs.py`. |

---

## Prerequisites

- **Python 3.10+**
- Required packages:

```bash
pip install flask requests scikit-learn numpy matplotlib
```

- **3 storage node VMs** running on `192.168.92.21:5001`, `192.168.92.22:5002`, and `192.168.92.23:5003` (each exposing `/health`, `/upload/<filename>`, `/download/<filename>`, `/delete/<filename>` endpoints).

---

## How to Run

### 1. Start the Web Application (Main Dashboard)

```bash
Navigate to the project folder
python app.py
```

Opens the dashboard at **http://localhost:5000**. The coordinator will begin monitoring the 3 configured VMs and the ML model will be loaded (or trained on first run).

### 2. Train / Retrain the ML Model (Standalone)

```bash
Navigate to the project folder
python ml_model.py
```

Trains the Gradient Boosting Regressor on 5000 synthetic samples, prints MSE, R², and feature importances, saves the model to `placement_model.pkl`, and runs a few test predictions.

### 3. Generate Report Graphs

```bash
Navigate to the project folder
python generate_graphs.py
```

Reads `placement_data.json` and outputs 6 PNG charts in the same directory. Make sure the data file exists first — you can export it from the running dashboard at `http://localhost:5000/api/export/placements`.

---

## API Endpoints (served by `app.py`)

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Dashboard UI |
| `/upload` | POST | Upload a file (multipart form) |
| `/download/<filename>` | GET | Download a stored file |
| `/delete/<filename>` | POST | Delete a stored file |
| `/api/nodes` | GET | Node health & metrics (JSON) |
| `/api/files` | GET | File metadata & replica info (JSON) |
| `/api/placement/<filename>` | GET | Placement details for a file (JSON) |
| `/api/model/info` | GET | ML model training metrics (JSON) |
| `/api/placements` | GET | Full placement decision log (JSON) |
| `/api/risk` | GET | Per-node risk scores (JSON) |
| `/api/availability` | GET | Per-file availability % (JSON) |
| `/api/migrations` | GET | Proactive migration log (JSON) |
| `/api/overhead` | GET | Average replication factor (JSON) |
| `/api/chart-data` | GET | Aggregated data for dashboard charts (JSON) |
| `/api/export/placements` | GET | Download full placement + migration history as JSON |
