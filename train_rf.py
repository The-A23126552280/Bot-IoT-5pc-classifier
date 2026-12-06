#!/usr/bin/env python3

import os
from pyspark.sql import SparkSession
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

# 1. Start SparkSession connected to Hadoop YARN & HDFS
spark = (
    SparkSession.builder
    .appName("BotIoT-RandomForest")
    .master("yarn")  # Runs on Hadoop YARN resource manager
    .config("spark.executor.memory", "2g")
    .config("spark.driver.memory", "2g")
    .getOrCreate()
)

user = os.environ.get("USER")
hdfs_input = f"hdfs:///user/{user}/bot-iot/clean/bot-iot_clean.csv"
hdfs_model_out = f"hdfs:///user/{user}/bot-iot/model/spark_rf"

# 2. Read headerless 36-column CSV from HDFS
df = spark.read.csv(hdfs_input, header=False, inferSchema=True)

# 3. Map your exact descriptor: C N C 3 N C 28 N L (0-indexed: _c0 to _c35)
cat_cols = ["_c0", "_c2", "_c6"]
label_col = "_c35"
num_cols = [f"_c{i}" for i in range(35) if f"_c{i}" not in cat_cols]

# Index categorical columns + label column
indexers = [
    StringIndexer(inputCol=c, outputCol=f"{c}_idx", handleInvalid="keep")
    for c in cat_cols
]
label_indexer = StringIndexer(inputCol=label_col, outputCol="label")

# Assemble all 35 predictor features into a single vector
feature_inputs = [f"{c}_idx" for c in cat_cols] + num_cols
assembler = VectorAssembler(inputCols=feature_inputs, outputCol="features", handleInvalid="skip")

# 4. Configure Random Forest (matching your Mahout -t 100 -sl 5 settings)
rf = RandomForestClassifier(
    labelCol="label",
    featuresCol="features",
    numTrees=100,
    featureSubsetStrategy="5",
    maxDepth=10,
    seed=42,
)

pipeline = Pipeline(stages=indexers + [label_indexer, assembler, rf])

# 5. Split 80% Train / 20% Test and Train
train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)
print(f"Training rows: {train_df.count()} | Testing rows: {test_df.count()}")

model = pipeline.fit(train_df)
predictions = model.transform(test_df)

# 6. Evaluate Accuracy & F1-Score
for metric in ["accuracy", "f1", "weightedPrecision", "weightedRecall"]:
    evaluator = MulticlassClassificationEvaluator(
        labelCol="label", predictionCol="prediction", metricName=metric
    )
    print(f"{metric}: {evaluator.evaluate(predictions):.4f}")

# 7. Print Confusion Matrix
print("\nConfusion Matrix (label vs prediction):")
predictions.groupBy("label", "prediction").count().orderBy("label", "prediction").show()

# 8. Save trained model to HDFS
model.write().overwrite().save(hdfs_model_out)
print(f"Model saved to {hdfs_model_out}")

spark.stop()

