# =========================================================
# IMPORTS & SYSTEM DEPENDENCIES
# =========================================================
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import tensorflow as tf
import numpy as np
import os

# =========================================================
# STAGE 1: API INITIALIZATION
# =========================================================
# Initialize the FastAPI application with metadata
app = FastAPI(title="PulseStream AI Inference Engine", version="1.0.0")

# =========================================================
# STAGE 2: MODEL LOADING & ARTIFACT INGESTION
# =========================================================
print("Loading TensorFlow SavedModel into memory...")
try:
    # Dynamically resolve the absolute path to the production artifact
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, "saved_model/1")
    
    # Load the Keras 3 exported model and its serving signature
    model = tf.saved_model.load(model_path)
    serving_fn = model.signatures['serving_default']
except Exception as e:
    print(f"Error loading model: {e}")

# =========================================================
# STAGE 3: DATA SCHEMA DEFINITION (PYDANTIC)
# =========================================================
# Define the incoming JSON payload structure matching the Spark feature output
class UserBehavior(BaseModel):
    scroll_velocity: float
    dwell_time: float
    items_viewed_in_session: float
    item_category_index: float
    device_type_index: float
    intensity_score: float

# =========================================================
# STAGE 4: HEALTH CHECK ENDPOINT (GET)
# =========================================================
@app.get("/health")
def health_check():
    """Liveness probe for Kubernetes and Docker container health monitoring."""
    return {"status": "healthy", "model_loaded": True}

# =========================================================
# STAGE 5: INFERENCE ENDPOINT (POST)
# =========================================================
@app.post("/predict")
def predict_engagement(data: UserBehavior):
    """Ingests real-time user behavior, runs inference, and returns engagement probability."""
    try:
        # 1. Format the incoming JSON into a 2D array [1, 6]
        input_features = [
            data.scroll_velocity,
            data.dwell_time,
            data.items_viewed_in_session,
            data.item_category_index,
            data.device_type_index,
            data.intensity_score
        ]
        
        # 2. Convert to a TensorFlow constant
        input_tensor = tf.constant([input_features], dtype=tf.float32)
        
        # 3. Execute Sub-Second Inference
        prediction = serving_fn(input_tensor)
        
        # 4. Extract the probability score
        # Keras 3 dynamically names the output tensor (usually 'output_0')
        output_key = list(prediction.keys())[0]
        prob = float(prediction[output_key].numpy()[0][0])
        
        # 5. Return JSON Response
        return {
            "engagement_probability": round(prob, 4),
            "will_engage": bool(prob > 0.5)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))