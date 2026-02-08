import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from src.model import CSRNet
from src.dataset import CrowdDataset

# Configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
LR = 1e-5
BATCH_SIZE = 1 # CSRNet typically uses batch size 1 due to varied image sizes
EPOCHS = 1
DATA_PATH = './data/ShanghaiTech/part_A/train_data/images/'

def train():
    # Transforms
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # Dataset & Loader
    dataset = CrowdDataset(DATA_PATH, transform=transform)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    # Model definition
    model = CSRNet(load_weights=False).to(device)
    
    # Loss: Euclidean Distance (MSE)
    criterion = nn.MSELoss(size_average=False).to(device)
    optimizer = optim.SGD(model.parameters(), lr=LR, momentum=0.95)

    print("Starting training...")
    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0
        for i, (img, target) in enumerate(dataloader):
            img = img.to(device)
            target = target.unsqueeze(0).to(device)

            optimizer.zero_grad()
            output = model(img)
            
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
        print(f"Epoch {epoch+1}/{EPOCHS} - Loss: {epoch_loss/len(dataloader):.4f}")
        
        # Save Checkpoint
        torch.save(model.state_dict(), f'./saved_models/csrnet_epoch_{epoch+1}.pth')

if __name__ == "__main__":
    train()