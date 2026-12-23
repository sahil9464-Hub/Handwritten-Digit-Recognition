import torch
import torch.nn as nn

from dataset import test_loader
from model import DigitClassifier

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Create the same neural network architecture
model = DigitClassifier().to(device)

# Load the trained weights
model.load_state_dict(
    torch.load(
        "models/digit_model.pth",
        map_location=device,
        weights_only=True
    )
)

# Switch to evaluation mode
model.eval()

criterion = nn.CrossEntropyLoss()

total_loss = 0
correct = 0
total = 0

# Test the model without calculating gradients
with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        loss = criterion(outputs, labels)

        total_loss += loss.item() * labels.size(0)

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

test_loss = total_loss / total
test_accuracy = 100 * correct / total

print("Test images:", total)
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy:.2f}%")