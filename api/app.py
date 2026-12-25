import pandas as pd
from pathlib import Path
from joblib import load

from fastapi import FastAPI
from fastapi.responses import Response
from api.models import CianObject

model = load(Path(".").parent / "models" / "model.joblib")
app = FastAPI()

@app.get("/")
async def main():
    return "OK"

@app.post("/predict")
async def predict(cian_object: CianObject):
    try:
        df = pd.DataFrame([cian_object.model_dump()])
        prediction = model.predict(df)[0]

        return float(prediction)
    except Exception as e:
        return Response(content="Internal Error", status_code=500)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
