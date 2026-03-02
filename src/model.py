import tensorflow as tf
from tensorflow.keras.applications.resnet50 import preprocess_input
import numpy as np
from PIL import Image
import os
import logging

# Configure basic logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AnimalClassifier:
    """
    Inference class for the Cat & Dog Image Classifier using TensorFlow / Keras.
    """
    def __init__(self, model_path: str = "models/model.keras"):
        self.model_path = model_path
        self.classes = ['Cat', 'Dog']
        self.target_size = (224, 224)
        self.model = self._load_model()

    def _load_model(self) -> tf.keras.Model:
        """
        Loads the trained Keras model, or returns a basic model for fail-safe if weights don't exist.
        """
        logger.info(f"Attempting to load Keras model from {self.model_path}")
        
        if os.path.exists(self.model_path):
            try:
                model = tf.keras.models.load_model(self.model_path)
                logger.info("Successfully loaded Keras model weights.")
                return model
            except Exception as e:
                logger.error(f"Error loading model: {e}")
        else:
            logger.warning(f"Model weights not found at {self.model_path}. Please train the model first.")
            # Create a dummy model so the API doesn't crash on startup
            # This is strictly for demonstration before training
        
        dummy_input = tf.keras.Input(shape=(224, 224, 3))
        dummy_output = tf.keras.layers.Dense(2, activation='softmax')(tf.keras.layers.GlobalAveragePooling2D()(dummy_input))
        return tf.keras.Model(inputs=dummy_input, outputs=dummy_output)

    def predict(self, image: Image.Image) -> dict:
        """
        Runs inference on a PIL image using TensorFlow.
        Returns a dictionary with 'predicted_class' and 'confidence'.
        """
        if image.mode != "RGB":
            image = image.convert("RGB")
            
        # Resize according to model requirements (ResNet50 uses 224x224)
        image = image.resize(self.target_size)
        
        # Convert PIL image to numpy array
        img_array = tf.keras.preprocessing.image.img_to_array(image)
        
        # Expand dimensions to create a batch of 1
        img_array = np.expand_dims(img_array, axis=0)
        
        # Preprocess input depending on the architecture
        # If the model used MobileNet or ResNet from keras.applications, we should preprocess
        # Note: If the notebook scales by 1./255 during training, adjust this.
        # Here we assume standard keras preprocessing.
        img_preprocessed = preprocess_input(img_array)

        # Predict
        predictions = self.model.predict(img_preprocessed)
        probabilities = predictions[0] # First item in batch
        
        # If output is categorical [prob_cat, prob_dog]
        predicted_idx = np.argmax(probabilities)
        confidence = float(probabilities[predicted_idx])
        predicted_class = self.classes[predicted_idx]
        
        return {
            "predicted_class": predicted_class,
            "confidence": confidence
        }
