# Cybersecurity Log Analytics and Threat Classification

An end-to-end Big Data pipeline for distributed preprocessing, schema description, machine learning-based intrusion detection, and real-time inference on the **UNSW Bot-IoT (5% subset)** cybersecurity dataset using **Apache Hadoop (HDFS & YARN)**, **Apache Mahout**, **Apache Spark (PySpark MLlib)**, and **FastAPI**.

---

## Architecture & Workflow

```text
Raw Bot-IoT CSVs (4 partitions, 3.67M rows)
│
▼  preprocess.py (Pandas + sed sanitization)
Cleaned Headerless CSV (3,668,522 rows × 36 cols)
│
▼  HDFS Storage (/user/$USER/bot-iot/clean/)
Dataset Descriptor (.info) via Apache Mahout Describe
│
▼  PySpark MLlib on YARN (train_rf.py)
Trained Random Forest PipelineModel (HDFS)
│
▼  FastAPI + Web UI (app.py & index.html)
Real-Time Network Flow Threat Classification
```

---

## Tech Stack & Environment

* **Dataset:** UNSW_2018_IoT_Botnet_Full5pc (`_1.csv` to `_4.csv`, 3,668,522 records)
* **Storage & Resource Management:** Hadoop 3.x (HDFS on port `9000`, YARN ResourceManager on `8088` / `8032`)
* **Dataset Descriptor:** Apache Mahout `0.13.0` (`mahout-mr-0.13.0-job.jar`)
* **Distributed ML Engine:** Apache Spark `3.5.x` (`PySpark MLlib`) on Java 8
* **Python Environment:** Python 3.13 managed via `uv`
* **Serving & Frontend:** FastAPI, Uvicorn, HTML/JS (`index.html`)

---

## Project Structure

```text
Bot-IoT-5pc/
├── All features/               # Raw Bot-IoT 5% CSV partitions (1–4)
├── clean/                      # Preprocessed headerless CSV output
├── preprocess.py               # Merges raw CSVs, filters 36 features, drops NaNs
├── train_rf.py                 # PySpark MLlib Random Forest pipeline on YARN
├── app.py                      # FastAPI inference server loading HDFS model
├── index.html                  # Web interface for testing network flow JSONs
├── pyproject.toml              # uv Python dependency manifest
└── README.md

```

---

## Step-by-Step Execution

### 1. Data Preprocessing & Sanitization (`preprocess.py`)

The four raw Bot-IoT CSV partitions (`UNSW_2018_IoT_Botnet_Full5pc_1.csv` through `_4.csv`) are merged, filtered down to **35 network flow features + 1 binary target (`attack`)**, stripped of missing values and headers, and sanitized so space-containing flag tokens (e.g., `e s`, `e d`) are underscored (`e_s`, `e_d`) for Mahout compatibility:

```bash
source .venv/bin/activate
./preprocess.py
sed -i 's/ /_/g' ./clean/bot-iot_clean.csv

```

* **Output shape:** `(3668522, 36)` saved to `./clean/bot-iot_clean.csv` (~681 MB).

---

### 2. Hadoop & HDFS Ingestion

Configured single-node Hadoop (`core-site.xml`, `hdfs-site.xml`, and `yarn-site.xml`) and uploaded the sanitized dataset to HDFS:

```bash
hdfs dfs -mkdir -p /user$USER//bot-iot/clean
hdfs dfs -put ./clean/bot-iot_clean.csv /user/$USER/bot-iot/clean/
hdfs dfs -ls /user/$USER/bot-iot/clean

```

Sanity-checked field counts and whitespace formatting directly on HDFS before generating descriptors:

```bash
hdfs dfs -cat bot-iot/clean/bot-iot_clean.csv | tr -d '\r' | awk -F',' 'NF != 36 {print "Line:", NR, "Cols:", NF; exit}'

```

---

### 3. Dataset Descriptor Generation (Apache Mahout)

Used Apache Mahout's `Describe` tool over Hadoop MapReduce to generate the binary dataset descriptor (`.info`) defining categorical (`C`), numerical (`N`), and label (`L`) column types across all 36 attributes:

```bash
hadoop jar $MAHOUT_HOME/mahout-mr-0.13.0-job.jar \
  org.apache.mahout.classifier.df.tools.Describe \
  -p bot-iot/clean/bot-iot_clean.csv \
  -f bot-iot/clean/bot-iot.info \
  -d C N C 3 N C 28 N L

```

---

### 4. Distributed Random Forest Training (`train_rf.py` on Spark + YARN)

Trained a distributed Random Forest classifier using PySpark MLlib (`StringIndexer` + `VectorAssembler` + `RandomForestClassifier`) on an **80/20 train-test split** (`2,934,521` training rows / `734,001` testing rows) scheduled across YARN containers:

```bash
export HADOOP_CONF_DIR=$HADOOP_HOME/etc/hadoop
./train_rf.py

```

* **Saved Model Artifact:** `hdfs:///user/$USER/bot-iot/model/spark_rf`

---

## Evaluation Results

Evaluated on **734,001** held-out test flows:

| Metric | Score |
| --- | --- |
| **Accuracy** | `1.0000` |
| **F1 Score** | `1.0000` |
| **Weighted Precision** | `1.0000` |
| **Weighted Recall** | `1.0000` |

### Confusion Matrix (`label` vs. `prediction`)

| Actual \ Predicted | `0.0` (Attack) | `1.0` (Normal) | Total |
| --- | --- | --- | --- |
| **`0.0` (Attack)** | **733,893** | 0 | 733,893 |
| **`1.0` (Normal)** | 0 | **108** | 108 |

---

## Real-Time Web Inference Interface (`app.py` & `index.html`)

The trained Spark `PipelineModel` is served directly from HDFS through a **FastAPI** backend (`app.py`) paired with a browser frontend (`index.html`).

### Start the Server

```bash
export HADOOP_CONF_DIR=$HADOOP_HOME/etc/hadoop
uv run uvicorn app:app --host 0.0.0.0 --port 8000 --reload

```

* **Web UI:** `http://localhost:8000`
* **API Docs (Swagger):** `http://localhost:8000/docs`
* **Endpoints:**
* `GET /` — Serves `index.html`
* `GET /schema` — Returns the HDFS model path, class labels, and expected feature columns
* `POST /predict` — Accepts a JSON feature dictionary and returns `ATTACK` / `NORMAL` classification with class probabilities

---

1. `hdfs_loading_csv_files png` — running `hdfs dfs -put`
![App screenshot](img/screenshot_01.png)

1. `preprocess_run png` — running `./preprocess.py` and `hdfs dfs -put`
![App screenshot](img/screenshot_02.png)
![App screenshot](img/screenshot_03.png)

1. `hdfs_sanitize png` — `awk` / `sed` validation & re-upload
![App screenshot](img/screenshot_04.png)

1. `mahout_describe png` — `hadoop jar ... Describe` generating `bot-iot.info`
![App screenshot](img/screenshot_05.png)
![App screenshot](img/screenshot_06.png)

1. `spark_training png` — `./train_rf.py` running on YARN (`Stage 17`)
1. `results png` — final accuracy, F1, precision/recall, and confusion matrix
![App screenshot](img/screenshot_08.png)
![App screenshot](img/screenshot_09.png)

1. `fastapi_ui png` — screenshot of your `http://localhost:8000` web UI classifying a flow
![App screenshot](img/screenshot_10.png)

