from pyspark.sql import SparkSession
from pyspark.sql.functions import col
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml import Pipeline


def main():
    spark = SparkSession.builder.appName("HeartDiseaseSpark").getOrCreate()

    # Load data with Spark
    data = spark.read.option("header", "true").option("inferSchema", "true").csv("data.csv")
    print("Loaded data with Spark:")
    data.printSchema()

    # Convert target values to 0/1 labels for binary classification
    data = data.withColumn("label", (col("target") - 1).cast("double"))

    feature_columns = [c for c in data.columns if c not in ("target", "label")]
    assembler = VectorAssembler(inputCols=feature_columns, outputCol="raw_features")
    scaler = StandardScaler(inputCol="raw_features", outputCol="features")
    lr = LogisticRegression(featuresCol="features", labelCol="label", maxIter=100)

    pipeline = Pipeline(stages=[assembler, scaler, lr])

    train, test = data.randomSplit([0.8, 0.2], seed=42)
    print(f"Training rows: {train.count()}, test rows: {test.count()}")

    model = pipeline.fit(train)
    predictions = model.transform(test)

    evaluator = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="accuracy")
    accuracy = evaluator.evaluate(predictions)
    print(f"Spark test accuracy: {accuracy:.4f}")

    predictions.select("label", "prediction", *feature_columns).show(10)

    # Save the Spark pipeline model
    model_path = "spark_model"
    model.write().overwrite().save(model_path)
    print(f"Spark model saved to: {model_path}")

    spark.stop()


if __name__ == "__main__":
    main()
