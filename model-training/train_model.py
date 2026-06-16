# =========================================================
# IMPORTS & SYSTEM DEPENDENCIES
# =========================================================
import os
import glob
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def main():
    # =========================================================
    # STAGE 1: PIPELINE INITIALIZATION & DATA LOADING
    # =========================================================
    print("Initializing TensorFlow Model Training Pipeline...")

    # Locate the CSV inside the Spark output directory
    # Spark creates a folder with part-xxxxx.csv files inside it
    spark_output_path = "../data-pipeline/processed_clickstream/*.csv"
    csv_files = glob.glob(spark_output_path)
    
    if not csv_files:
        raise FileNotFoundError("Could not find the processed Spark output CSV file. Ensure pathing is correct.")
    
    csv_path = csv_files[0]
    print(f"Loading feature matrix from: {csv_path}")
    df = pd.read_csv(csv_path)

    # =========================================================
    # STAGE 2: FEATURE SELECTION & LABEL SEPARATION
    # =========================================================
    X = df[[
        "scroll_velocity", 
        "dwell_time", 
        "items_viewed_in_session", 
        "item_category_index", 
        "device_type_index",
        "intensity_score"
    ]].values
    
    y = df["will_engage_with_ad"].values

    # =========================================================
    # STAGE 3: DATA SPLITTING & FEATURE SCALING
    # =========================================================
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # =========================================================
    # STAGE 4: NEURAL NETWORK ARCHITECTURE
    # =========================================================
    print("Building classification network layers...")
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(X_train_scaled.shape[1],)),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(32, activation='relu'),
        # Sigmoid outputs a localized probability score between 0.0 and 1.0
        tf.keras.layers.Dense(1, activation='sigmoid') 
    ])

    # =========================================================
    # STAGE 5: MODEL COMPILATION
    # =========================================================
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
    )

    # =========================================================
    # STAGE 6: MODEL TRAINING
    # =========================================================
    print("Starting model training epochs...")
    history = model.fit(
        X_train_scaled, y_train,
        validation_data=(X_test_scaled, y_test),
        epochs=10,
        batch_size=256,
        verbose=1
    )

    # =========================================================
    # STAGE 7: PRODUCTION ARTIFACT EXPORT
    # =========================================================
    # Production tools like TF Serving require a version subfolder (e.g., /1/)
    export_path = "./saved_model/1"
    print(f"Exporting production model artifact to: {export_path}")
    model.export(export_path)
    print("Model artifact successfully compiled and saved!")

# =========================================================
# EXECUTION ENTRY POINT
# =========================================================
if __name__ == "__main__":
    main()