# Cat & Dog Image Classifier

This repository contains a full end-to-end pipeline for a Cat vs. Dog image classifier.
It includes model training code, a FastAPI inference backend, and a Streamlit UI frontend.

## Project Structure
- `notebooks/train_model.ipynb`: Jupyter Notebook containing the training pipeline (using TensorFlow/Keras).
- `src/`: Core ML code for model definition and inference.
- `api/`: FastAPI backend for handling predictions.
- `app/`: Streamlit frontend for interacting with the backend.
- `models/`: Directory where the trained model weights should be stored.

## Setup Instructions

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Train the Model**:
   - Open `notebooks/train_model.ipynb`.
   - Set the path to your dataset inside the notebook.
   - Run the notebook to train and save the model to `models/model.keras`.

3. **Run the API (Backend)**:
   Ensure your model weight file is at `models/model.keras` before starting the server.
   ```bash
   uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
   ```

4. **Run the UI (Frontend)**:
   In a separate terminal:
   ```bash
   streamlit run app/ui.py
   ```
   
   Open the provided URL in your browser to access the Cat & Dog Image Classifier UI.
