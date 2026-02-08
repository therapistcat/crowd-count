import os
from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
import torch
from torchvision import transforms
from src.model import CSRNet
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as CM
import io
import base64

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max-limit

# Ensure upload directory exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = None

def load_model():
    global model
    try:
        model_path = './saved_models/csrnet_epoch_1.pth' # Default to epoch 1
        # Check if model exists, if not list dir and take latest
        if not os.path.exists(model_path):
             saved_models = sorted(os.listdir('./saved_models'))
             if saved_models:
                 model_path = os.path.join('./saved_models', saved_models[-1])
        
        print(f"Loading model from {model_path}")
        model = CSRNet().to(device)
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint)
        model.eval()
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Error loading model: {e}")

load_model()

def process_image(img_path):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    img = Image.open(img_path).convert('RGB')
    img_tensor = transform(img).unsqueeze(0).to(device)
    
    with torch.no_grad():
        output = model(img_tensor)
        
    density_map = output.detach().cpu().numpy().squeeze()
    count = np.sum(density_map)
    
    return count, density_map

def generate_heatmap_base64(density_map):
    plt.figure(figsize=(10, 8))
    plt.imshow(density_map, cmap=CM.jet)
    plt.axis('off')
    
    # Save to a bytes buffer
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0)
    plt.close()
    buf.seek(0)
    
    # Encode to base64
    heatmap_base64 = base64.b64encode(buf.getvalue()).decode('utf-8')
    return heatmap_base64

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    
    if file:
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        try:
            count, density_map = process_image(filepath)
            heatmap_b64 = generate_heatmap_base64(density_map)
            
            return jsonify({
                'count': float(count),
                'heatmap': heatmap_b64,
                'image_url': f"/static/uploads/{filename}"
            })
        except Exception as e:
            return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)
