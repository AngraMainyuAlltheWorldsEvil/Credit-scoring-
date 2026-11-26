import pickle
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel

with open("pipeline_credit.pkl", "rb") as f:
    saved = pickle.load(f)

pipeline = saved["pipeline"]                 
selected_features = saved["selected_features"] 



feature_names = [
    "Seniority","Home","Time","Age","Marital","Records","Job",
    "Expenses","Income","Assets","Debt","Amount","Price"
]

app = FastAPI(title="Credit Scoring API")


class ClientData(BaseModel):
    Seniority: float
    Home: float
    Time: float
    Age: float
    Marital: float
    Records: float
    Job: float
    Expenses: float
    Income: float
    Assets: float
    Debt: float
    Amount: float
    Price: float


@app.post("/predict/")
def predict(client: ClientData):

    data = client.dict()
    x = np.array([data[col] for col in feature_names])

    x_selected = x[selected_features].reshape(1, -1)

    pred = pipeline.predict(x_selected)[0]
    proba = pipeline.predict_proba(x_selected)[0]

    return {
        "prediction": int(pred),
        "probability_0": float(proba[0]),
        "probability_1": float(proba[1])
    }