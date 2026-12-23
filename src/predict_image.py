import torch
from PIL import Image
from torchvision import transforms
from pathlib import Path
from model import DigitClassifier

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

# Find all images inside input folder
input_folder = Path("input")

image_files = [
    file for file in input_folder.iterdir()
    if file.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
]

if not image_files:
    print("No images found in input folder.")
    exit()

transform = transforms.ToTensor()

# Loop through every image
with torch.no_grad():
    for file in sorted(image_files):

        image = Image.open(file).convert("L")

        # Remove background noise
        image = image.point(lambda p: 0 if p < 50 else p)

        # Crop digit
        bbox = image.getbbox()

        if bbox is None:
            print(f"{file.name}: No digit detected")
            continue

        image = image.crop(bbox)

        # Resize while maintaining proportions
        scale = 20 / max(image.size)
        width = max(1, round(image.width * scale))
        height = max(1, round(image.height * scale))

        image = image.resize(
            (width, height),
            Image.Resampling.LANCZOS
        )

        # Center digit on black background
        canvas = Image.new("L", (28, 28), 0)

        x = (28 - width) // 2
        y = (28 - height) // 2

        canvas.paste(image, (x, y))

        # Convert to tensor
        inputs = transform(canvas).unsqueeze(0)

        # Predict
        output = model(inputs)
        prediction = output.argmax(dim=1).item()

        print(f"{file.name} -> Predicted Digit: {prediction}")