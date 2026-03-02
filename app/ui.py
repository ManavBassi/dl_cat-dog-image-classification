import streamlit as st
import requests
from PIL import Image
import io

# FastAPI endpoint
API_URL = "http://localhost:8000/predict/"

# --- Page Configuration ---
st.set_page_config(
    page_title="Cat vs Dog Image Classifier",
    page_icon="🐾",
    layout="centered",
    initial_sidebar_state="expanded",
)

# --- Custom CSS for Styling ---
st.markdown("""
<style>
    .main-title {
        font-family: 'Inter', sans-serif;
        color: #FF4B4B;
        text-align: center;
        font-weight: 800;
        margin-bottom: 0px;
    }
    .sub-title {
        text-align: center;
        color: #6e6e80;
        margin-bottom: 30px;
    }
    .prediction-card {
        background: linear-gradient(135deg, #1f1c2c 0%, #928DAB 100%);
        padding: 20px;
        border-radius: 15px;
        color: white;
        text-align: center;
        margin-top: 20px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
    }
    .pred-text {
        font-size: 2.5em;
        font-weight: bold;
        margin: 0;
        padding: 0;
    }
    .conf-text {
        font-size: 1.2em;
        opacity: 0.9;
        margin-top: 5px;
    }
    .footer {
        text-align: center;
        margin-top: 50px;
        font-size: 0.8em;
        color: #888;
    }
</style>
""", unsafe_allow_html=True)

# --- App Header ---
st.markdown("<h1 class='main-title'>🐱 Cat & Dog Classifier 🐶</h1>", unsafe_allow_html=True)
st.markdown("<p class='sub-title'>Upload an image and our AI will tell you if it's a Cat or a Dog!</p>", unsafe_allow_html=True)

# --- Sidebar Information ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2171/2171990.png", width=150)
    st.markdown("### How it works")
    st.info("1. Upload an image (JPG, JPEG, PNG)\n2. The image is sent to a FastAPI backend.\n3. A TensorFlow Keras model returns the classification along with confidence.")
    st.markdown("### API Status")
    try:
        response = requests.get("http://localhost:8000/")
        if response.status_code == 200:
            st.success("Backend API is Online 🟢")
        else:
            st.warning("Backend API is reachable but returned an error.")
    except requests.exceptions.ConnectionError:
        st.error("Backend API is Offline 🔴. Please run `uvicorn api.main:app`.")

# --- File Uploader ---
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display the uploaded image
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", use_column_width=True, output_format="auto")

    # Predict Button
    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("Classify Image 🚀", use_container_width=True):
        with st.spinner('Analyzing...'):
            try:
                # Prepare the file for sending via HTTP POST
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                response = requests.post(API_URL, files=files)
                
                if response.status_code == 200:
                    result = response.json()
                    prediction = result["prediction"]
                    confidence = result["confidence"]
                    
                    # Choose emoji based on prediction
                    emoji = "🐱" if prediction == "Cat" else "🐶"
                    
                    # Display stylish result block
                    st.markdown(f"""
                        <div class="prediction-card">
                            <p class="pred-text">It's a {prediction}! {emoji}</p>
                            <p class="conf-text">Confidence: {confidence}</p>
                        </div>
                    """, unsafe_allow_html=True)
                    
                    if float(confidence.strip('%')) < 60.0:
                        st.warning("Confidence is a bit low. The model might be unsure.")
                        
                else:
                    st.error(f"Error from API: {response.status_code} - {response.text}")
                    
            except requests.exceptions.ConnectionError:
                st.error("Could not connect to the Backend API. Make sure `uvicorn api.main:app` is running.")
            except Exception as e:
                st.error(f"An unexpected error occurred: {e}")

st.markdown("<div class='footer'>Built with FastAPI, TensorFlow, and Streamlit</div>", unsafe_allow_html=True)
