import streamlit as st
import torch
from PIL import Image
from torchvision import transforms
from src.model import DigitClassifier

st.title("Handwritten Digit Recognition")

# Load trained model
model = DigitClassifier()

model.load_state_dict(
    torch.load(
        "models/digit_model.pth",
        map_location="cpu",
        weights_only=True
    )
)

model.eval()

# Upload image
uploaded_file = st.file_uploader(
    "Upload a handwritten digit",
    type=["png", "jpg", "jpeg", "webp"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("L")

    st.image(image, caption="Uploaded Image", width=250)

    if st.button("Predict Digit"):

        # Remove background noise
        image = image.point(lambda p: 0 if p < 50 else p)

        bbox = image.getbbox()

        if bbox is None:
            st.error("No digit detected.")
            st.stop()

        image = image.crop(bbox)

        # Resize while maintaining proportions
        scale = 20 / max(image.size)

        width = max(1, round(image.width * scale))
        height = max(1, round(image.height * scale))

        image = image.resize(
            (width, height),
            Image.Resampling.LANCZOS
        )

        # Center digit
        canvas = Image.new("L", (28, 28), 0)

        x = (28 - width) // 2
        y = (28 - height) // 2

        canvas.paste(image, (x, y))

        # Convert to tensor
        inputs = transforms.ToTensor()(canvas).unsqueeze(0)

        # Prediction
        with torch.no_grad():
            output = model(inputs)
            probabilities = torch.softmax(output, dim=1)

            prediction = probabilities.argmax(dim=1).item()
            confidence = probabilities[0, prediction].item()

        st.image(canvas, caption="Processed Image", width=150)

        st.success(f"Predicted Digit: {prediction}")
        st.write(f"Model Confidence: {confidence * 100:.2f}%")