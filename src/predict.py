import torch
import matplotlib.pyplot as plt

from dataset import test_data
from model import DigitClassifier

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = DigitClassifier().to(device)

model.load_state_dict(
    torch.load(
        "models/digit_model.pth",
        map_location=device,
        weights_only=True
    )
)

model.eval()

plt.figure(figsize=(12, 5))

with torch.no_grad():
    for i in range(10):
        image, label = test_data[i]

        inputs = image.unsqueeze(0).to(device)
        outputs = model(inputs)
        prediction = outputs.argmax(dim=1).item()

        plt.subplot(2, 5, i + 1)
        plt.imshow(image.squeeze().numpy(), cmap="gray")
        plt.title(f"Predicted: {prediction}\nActual: {label}")
        plt.axis("off")

plt.tight_layout()
plt.savefig("predictions.png", dpi=150)
plt.close()

print("Predictions saved successfully!")