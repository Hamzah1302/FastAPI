from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
import tensorflow as tf
import numpy as np
from PIL import Image
import io

# Load model
model = tf.keras.models.load_model("best_model.keras")

# Label kelas
class_names = ['cat', 'chicken', 'horse', 'spider']

app = FastAPI()

# Home route
@app.get("/")
def home():
    return {"message": "Animal Classification API Running"}

# Predict route
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        # Read image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")

        # Resize image
        image = image.resize((224, 224))

        # Convert to numpy
        img_array = np.array(image)

        # Preprocess
        img_array = tf.keras.applications.mobilenet_v2.preprocess_input(img_array)

        # Add batch dimension
        img_array = np.expand_dims(img_array, axis=0)

        # Prediction
        prediction = model.predict(img_array)

        predicted_class = class_names[np.argmax(prediction)]
        confidence = float(np.max(prediction) * 100)

        return JSONResponse({
            "prediction": predicted_class,
            "confidence": round(confidence, 2)
        })

    except Exception as e:
        return JSONResponse({
            "error": str(e)
        }, status_code=500)