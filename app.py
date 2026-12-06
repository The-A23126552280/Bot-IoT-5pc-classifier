from pathlib import Path
from contextlib import asynccontextmanager
from typing import Dict, Any, List

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel
from pyspark.sql import SparkSession
from pyspark.ml import PipelineModel

MODEL_PATH = "hdfs://localhost:9000/user/ikki/bot-iot/model/spark_rf"
HTML_FILE = Path(__file__).parent / "index.html"
CATEGORICAL_COLS = {"flgs", "proto", "state"}
state: Dict[str, Any] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    spark = (
        SparkSession.builder.appName("BotIoT-FastAPI-Inference")
        .master("local[2]")
        .config("spark.driver.memory", "2g")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    model = PipelineModel.load(MODEL_PATH)

    labels = []
    for stage in model.stages:
        if stage.__class__.__name__ == "StringIndexerModel" and stage.getOutputCol() == "label":
            labels = list(stage.labels)
            break
    if not labels:
        labels = list(model.stages[0].labels)

    feature_cols: List[str] = []
    for stage in model.stages:
        if stage.__class__.__name__ == "VectorAssembler":
            feature_cols = [
                col.removesuffix("_idx").removesuffix("_indexed")
                for col in stage.getInputCols()
            ]
            break

    state["spark"] = spark
    state["model"] = model
    state["labels"] = labels
    state["feature_cols"] = feature_cols
    print(f"Loaded model from {MODEL_PATH} | Labels: {labels} | Features ({len(feature_cols)}): {feature_cols}")
    yield
    spark.stop()


app = FastAPI(title="Bot-IoT Intrusion Detection API", lifespan=lifespan)


class FlowRequest(BaseModel):
    features: Dict[str, Any]


@app.get("/")
def home():
    return FileResponse(HTML_FILE)


@app.get("/schema")
def get_schema():
    return {
        "model_path": MODEL_PATH,
        "labels": state["labels"],
        "feature_cols": state["feature_cols"],
    }


@app.post("/predict")
def predict(req: FlowRequest):
    spark: SparkSession = state["spark"]
    model: PipelineModel = state["model"]
    feature_cols: List[str] = state["feature_cols"]
    labels: List[str] = state["labels"]

    row = {
        col: (
            str(req.features.get(col, "e"))
            if col in CATEGORICAL_COLS
            else float(req.features.get(col, 0.0))
        )
        for col in feature_cols
    }
    df = spark.createDataFrame([row])

    pred_row = model.transform(df).select("prediction", "probability").collect()[0]
    pred_idx = int(pred_row["prediction"])
    probs = [round(float(p), 6) for p in pred_row["probability"]]
    raw_label = labels[pred_idx] if pred_idx < len(labels) else str(pred_idx)

    verdict = "ATTACK" if str(raw_label) in ("1", "1.0", "Attack") else "NORMAL"

    return {
        "verdict": verdict,
        "raw_label": raw_label,
        "prediction_index": pred_idx,
        "probabilities": dict(zip(labels, probs)),
    }
