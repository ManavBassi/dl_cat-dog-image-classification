from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
import io
from PIL import Image
import os
import sys

# Add the parent directory to sys.path so we can import from src
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.model import AnimalClassifier

app = FastAPI(
    title="Cat & Dog Image Classifier API",
    description="API for classifying images as either a Cat or a Dog.",
    version="1.0.0"
)

# Initialize the classifier
# Make sure the models directory exists or the path is correct relative to where you run uvicorn
MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "model.keras")
classifier = None

@app.on_event("startup")
async def load_model():
    global classifier
    classifier = AnimalClassifier(model_path=MODEL_PATH)

@app.get("/")
def read_root():
    return {"message": "Welcome to the Cat & Dog Image Classifier API. Use the /predict/ endpoint to upload an image."}

@app.post("/predict/")
async def predict_image(file: UploadFile = File(...)):
    """
    Endpoint to receive an image and return the classification result.
    """
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File provided is not an image.")
    
    try:
        # Read image to memory
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        
        # Perform prediction
        result = classifier.predict(image)
        
        return JSONResponse(content={
            "filename": file.filename,
            "prediction": result["predicted_class"],
            "confidence": f"{result['confidence'] * 100:.2f}%"
        })
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An error occurred during processing: {str(e)}")
