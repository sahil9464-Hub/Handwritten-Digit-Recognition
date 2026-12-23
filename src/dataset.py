import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# Convert images into PyTorch tensors
transform = transforms.ToTensor()

# Load training dataset
train_data = datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

# Load testing dataset
test_data = datasets.MNIST(
    root="./data",
    train=False,
    download=True,
    transform=transform
)

# Set batch size
batch_size = 128

# Training DataLoader
train_loader = DataLoader(
    dataset=train_data,
    batch_size=batch_size,
    shuffle=True
)

# Testing DataLoader
test_loader = DataLoader(
    dataset=test_data,
    batch_size=batch_size,
    shuffle=False
)

if __name__ == "__main__":

    print("Training dataset:", len(train_data))
    print("Testing dataset:", len(test_data))

    print("Training batches:", len(train_loader))
    print("Testing batches:", len(test_loader))

    # Inspect one batch
    images, labels = next(iter(train_loader))

    print("Images shape:", images.shape)
    print("Labels shape:", labels.shape)

    # Visualize 10 handwritten digits
    plt.figure(figsize=(12, 4))

    for i in range(10):
        image, label = train_data[i]

        plt.subplot(2, 5, i + 1)
        plt.imshow(image.squeeze().numpy(), cmap="gray")
        plt.title(f"Label: {label}")
        plt.axis("off")

    plt.tight_layout()
    plt.savefig("mnist_samples.png", dpi=150)
    plt.close()

    print("Images saved successfully!")