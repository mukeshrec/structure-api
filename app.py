from fastapi import FastAPI
from pydantic import BaseModel
import joblib

app = FastAPI(title="Structure Recommendation API")

# Load model
model = joblib.load("structure_model.pkl")

# Input schema WITHOUT soil_type
class StructureInput(BaseModel):
    feasibility: str        # Yes or No
    latitude: float
    longitude: float
    roof_area: float
    open_space: float

@app.get("/")
def root():
    return {"message": "Structure API is running", "endpoint": "/predict-structure"}

@app.post("/predict-structure")
def predict(data: StructureInput):

    input_df = {
        "feasibility": [data.feasibility],
        "latitude": [data.latitude],
        "longitude": [data.longitude],
        "roof area": [data.roof_area],
        "open space": [data.open_space]
    }

    import pandas as pd
    df = pd.DataFrame(input_df)

    prediction = model.predict(df)[0]

    return {
        "input": data,
        "recommended_structure": prediction
    }

