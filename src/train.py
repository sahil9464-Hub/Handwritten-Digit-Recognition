import torch
import torch.nn as nn
from pathlib import Path

from dataset import train_loader
from model import DigitClassifier

# Select device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Create model
model = DigitClassifier().to(device)

# Loss function
criterion = nn.CrossEntropyLoss()

# Optimizer
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Number of epochs
epochs = 5

for epoch in range(epochs):

    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        # Clear previous gradients
        optimizer.zero_grad()

        # Forward pass
        outputs = model(images)

        # Calculate loss
        loss = criterion(outputs, labels)

        # Backpropagation
        loss.backward()

        # Update weights
        optimizer.step()

        # Calculate training accuracy and loss
        total_loss += loss.item() * labels.size(0)
        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    average_loss = total_loss / total
    accuracy = 100 * correct / total

    print(
        f"Epoch [{epoch + 1}/{epochs}] "
        f"Loss: {average_loss:.4f} "
        f"Accuracy: {accuracy:.2f}%"
    )

# Save trained model
Path("models").mkdir(exist_ok=True)
torch.save(model.state_dict(), "models/digit_model.pth")

print("Model saved successfully!")