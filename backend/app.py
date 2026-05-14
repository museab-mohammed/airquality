from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import pandas as pd
import os

app = FastAPI(title="Air Quality Prediction API")

# Allow requests from our React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins for development
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load the model artifact on startup
MODEL_PATH = "model.joblib"
model_artifact = None

@app.on_event("startup")
def load_model():
    global model_artifact
    if os.path.exists(MODEL_PATH):
        model_artifact = joblib.load(MODEL_PATH)
        print("Model loaded successfully.")
    else:
        print(f"Warning: Model file not found at {MODEL_PATH}. You must train the model first.")

@app.get("/features")
def get_features():
    """Returns the list of features required by the trained model so the frontend can build the form dynamically."""
    if not model_artifact:
        raise HTTPException(status_code=404, detail="Model not trained yet.")
    return {"features": model_artifact['features']}

@app.post("/predict")
async def predict(request: Request):
    """Predicts AQI based on provided features."""
    if not model_artifact:
        raise HTTPException(status_code=404, detail="Model not trained yet.")
        
    try:
        # Get JSON data from request
        data = await request.json()
        
        # Ensure all required features are present
        required_features = model_artifact['features']
        input_data = {}
        
        for feature in required_features:
            if feature not in data:
                raise HTTPException(status_code=400, detail=f"Missing required feature: {feature}")
            input_data[feature] = [float(data[feature])]
            
        # Create a DataFrame for prediction
        df = pd.DataFrame(input_data)
        
        # Predict
        model = model_artifact['model']
        prediction = model.predict(df)[0]
        
        return {
            "prediction": float(prediction),
            "features_used": input_data
        }
        
    except ValueError as e:
         raise HTTPException(status_code=400, detail="Invalid input. All feature values must be numbers.")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
        
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
