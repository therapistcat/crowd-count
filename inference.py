import torch
import torch.nn as nn
from torchvision import transforms
from src.model import CSRNet
from PIL import Image
import numpy as np
import os
import argparse
import matplotlib.pyplot as plt
import matplotlib.cm as CM
import cv2

# Configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def load_model(model_path):
    model = CSRNet().to(device)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint)
    model.eval()
    return model

def inference(model, img_path):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    img = Image.open(img_path).convert('RGB')
    # Resize if needed, or keep original. CSRNet handles various sizes but might need divisible by 8 or similar considerations.
    # For now, let's keep original size as CSRNet is fully convolutional.
    
    img_tensor = transform(img)
    img_tensor = img_tensor.unsqueeze(0).to(device)
    
    with torch.no_grad():
        output = model(img_tensor)
        
    # Output is density map (1, 1, H/8, W/8)
    density_map = output.detach().cpu().numpy().squeeze()
    count = np.sum(density_map)
    
    return count, density_map

def visualize(img_path, density_map, count):
    img = Image.open(img_path).convert('RGB')
    
    plt.figure(figsize=(10, 5))
    
    plt.subplot(1, 2, 1)
    plt.imshow(img)
    plt.title(f"Original Image\nPredicted Count: {count:.2f}")
    plt.axis('off')
    
    plt.subplot(1, 2, 2)
    # Resize density map to original image size for visualization overlay if desired, 
    # or just show the heatmap of the density map
    plt.imshow(density_map, cmap=CM.jet)
    plt.title("Density Map")
    plt.axis('off')
    
    output_filename = "inference_result.png"
    plt.savefig(output_filename)
    print(f"Result saved to {output_filename}")
    plt.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='CSRNet Inference')
    parser.add_argument('image', help='Path to input image')
    parser.add_argument('--model', default='./saved_models/csrnet_epoch_10.pth', help='Path to trained model')
    args = parser.parse_args()
    
    if not os.path.exists(args.model):
        print(f"Model file not found: {args.model}")
        # Try to find any model
        saved_models = os.listdir('./saved_models')
        if saved_models:
             latest_model = sorted(saved_models)[-1]
             args.model = os.path.join('./saved_models', latest_model)
             print(f"Using latest found model: {args.model}")
        else:
             print("No models found in ./saved_models. Please train first.")
             exit(1)

    print(f"Loading model from {args.model}")
    model = load_model(args.model)
    
    print(f"Processing {args.image}...")
    count, density_map = inference(model, args.image)
    
    print(f"Predicted Count: {count:.2f}")
    visualize(args.image, density_map, count)
