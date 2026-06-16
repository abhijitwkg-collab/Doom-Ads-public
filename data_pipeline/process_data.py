# =========================================================
# IMPORTS & SYSTEM DEPENDENCIES
# =========================================================
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when, avg
from pyspark.ml.feature import StringIndexer, VectorAssembler, StandardScaler

def main():
    # =========================================================
    # STAGE 1: SPARK SESSION INITIALIZATION
    # =========================================================
    print("Initializing distributed Spark Session...")
    spark = SparkSession.builder \
        .appName("PulseStream-Feature-Engine") \
        .master("local[*]") \
        .getOrCreate()

    # =========================================================
    # STAGE 2: DATA INGESTION
    # =========================================================
    print("Loading raw clickstream data...")
    raw_df = spark.read.csv("clickstream_data.csv", header=True, inferSchema=True)
    raw_df.show(5)

    # =========================================================
    # STAGE 3: DATA CLEANING & PREPROCESSING
    # =========================================================
    # Ensure there are no null values in critical behavioral columns
    cleaned_df = raw_df.na.drop(subset=["scroll_velocity", "dwell_time"])

    # =========================================================
    # STAGE 4: CATEGORICAL ENCODING
    # =========================================================
    # Convert text data (item_category, device_type) into numerical indices
    print("Encoding categorical behavioral metrics...")
    category_indexer = StringIndexer(inputCol="item_category", outputCol="item_category_index")
    device_indexer = StringIndexer(inputCol="device_type", outputCol="device_type_index")
    
    indexed_df = category_indexer.fit(cleaned_df).transform(cleaned_df)
    indexed_df = device_indexer.fit(indexed_df).transform(indexed_df)

    # =========================================================
    # STAGE 5: FEATURE ENGINEERING (BEHAVIOR RATIOS)
    # =========================================================
    # Create a derived feature representing user interaction intensity
    print("Engineering interactive behavior ratios...")
    processed_df = indexed_df.withColumn(
        "intensity_score", 
        (col("dwell_time") * 10) / (col("scroll_velocity") + 1)
    )

    # =========================================================
    # STAGE 6: FEATURE SELECTION & ASSEMBLING
    # =========================================================
    # Select the exact numerical features mapped to the TensorFlow model input
    feature_cols = [
        "scroll_velocity", 
        "dwell_time", 
        "items_viewed_in_session", 
        "item_category_index", 
        "device_type_index",
        "intensity_score"
    ]
    
    # Define the target variable column for binary classification
    target_col = "will_engage_with_ad"

    # Select final clean dataset
    final_data = processed_df.select(feature_cols + [target_col])

    # =========================================================
    # STAGE 7: DATA EXPORT
    # =========================================================
    print("Saving processed features to directory 'processed_clickstream'...")
    # Save as a single CSV for seamless ingestion by standard TensorFlow scripts
    final_data.coalesce(1).write.csv("processed_clickstream", header=True, mode="overwrite")
    
    print("Data processing pipeline executed successfully!")
    spark.stop()


if __name__ == "__main__":
    main()