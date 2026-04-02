import streamlit as st
import torch
from torchvision import transforms
from PIL import Image
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

# Import the model architecture
from main import SimpleModel

# ---- CONFIGURATION ----
st.set_page_config(page_title="Offroad Segmentation", page_icon="🚙", layout="wide")

st.title("🚙 Offroad AI Segmentation Demo")
st.write("Upload an image below to see our trained PyTorch model analyze and segment the terrain in real-time!")

# Use st.cache_resource so we only load the heavy model once!
@st.cache_resource
def load_model():
    model_path = Path(__file__).parent / "offroad_segmentation_model.pth"
    model = SimpleModel(num_classes=7)
    
    # Safely load the model weights
    try:
        model.load_state_dict(torch.load(model_path, weights_only=True))
        model.eval()
        return model
    except FileNotFoundError:
        return None

# Load the PyTorch Model
model = load_model()

if model is None:
    st.error("⚠️ Model weights not found! Please run `python main.py` to train and generate `offroad_segmentation_model.pth` first.")
    st.stop()

# ---- FILE UPLOAD ----
uploaded_file = st.file_uploader("Choose an offroad test image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # 1. Read & Display the original image
    image = Image.open(uploaded_file).convert("RGB")
    
    st.markdown("### Results")
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Original Image")
        st.image(image, use_container_width=True)

    # 2. Run Inference when the user is ready
    if st.button("🔍 Run Segmentation", type="primary"):
        with st.spinner('AI is analyzing the terrain...'):
            
            # Prepare image just like in training
            transform_img = transforms.Compose([
                transforms.Resize((256, 256)),
                transforms.ToTensor()
            ])
            
            input_tensor = transform_img(image).unsqueeze(0) # Add batch dimension

            # Predict without gradients
            with torch.no_grad():
                output = model(input_tensor)
                predicted_mask = torch.argmax(output, dim=1).squeeze(0).numpy()

            # 3. Apply a pretty colormap to the raw matrix so it looks beautiful
            # (We use plt.get_cmap to convert the [256,256] array into colored pixels)
            colormap = plt.get_cmap("jet")
            colored_mask = colormap(predicted_mask / 6.0) # Normalize 0-6 to 0-1 for colormap

            with col2:
                st.subheader("AI Segmentation Map")
                st.image(colored_mask, use_container_width=True)
                
        st.success("Analysis Complete!")
