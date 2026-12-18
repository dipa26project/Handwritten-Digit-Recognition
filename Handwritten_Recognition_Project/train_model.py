from src.model import train_model

if __name__ == "__main__":
    print("Starting MNIST model training...")
    train_model(epochs=5)
    print("Training completed!")
