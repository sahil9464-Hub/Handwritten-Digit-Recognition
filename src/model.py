import torch
import torch.nn as nn

class DigitClassifier(nn.Module):

    def __init__(self):
        super().__init__()

        self.flatten = nn.Flatten()

        self.fc1 = nn.Linear(784, 128)
        self.relu = nn.ReLU()

        self.fc2 = nn.Linear(128, 64)

        self.fc3 = nn.Linear(64, 10)

    def forward(self, x):

        x = self.flatten(x)

        x = self.fc1(x)
        x = self.relu(x)

        x = self.fc2(x)
        x = self.relu(x)

        x = self.fc3(x)

        return x
      
      
if __name__ == "__main__":

    model = DigitClassifier()

    sample = torch.randn(128, 1, 28, 28)

    output = model(sample)

    print("Input shape:", sample.shape)
    print("Output shape:", output.shape)
    print(model)