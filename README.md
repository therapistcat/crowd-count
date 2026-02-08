# Crowd Counting with CSRNet

This project implements a crowd counting solution using the CSRNet (Congested Scene Recognition Network) architecture. It provides tools for training the model on the ShanghaiTech dataset, running inference via command line, and a web-based interface for easy interaction.

## Features

- **Training Pipeline**: Scripts to train CSRNet on the ShanghaiTech Part A dataset.
- **Inference CLI**: Command-line tool to predict crowd counts on individual images.
- **Web Application**: A Flask-based web interface to upload images and visualize density maps and counts.
- **Density Map Generation**: Utilities to generate ground truth density maps from dataset annotations.

## Prerequisites

- Python 3.8+
- NVIDIA GPU with CUDA (recommended for training, though CPU works for inference)

## Installation

1.  **Clone the repository:**
    ```bash
    git clone <repository_url>
    cd <repository_name>
    ```

2.  **Create a virtual environment (optional but recommended):**
    ```bash
    python -m venv venv
    # On Windows:
    venv\Scripts\activate
    # On macOS/Linux:
    source venv/bin/activate
    ```

3.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

## Dataset Setup

Before training, you need to download and preprocess the dataset.

1.  **Download the ShanghaiTech Dataset:**
    This script downloads the dataset from Kaggle and sets up the directory structure in `data/ShanghaiTech`.
    ```bash
    python download_data.py
    ```

2.  **Generate Ground Truth Density Maps:**
    This step converts the point annotations into Gaussian density maps required for training.
    *Note: This process may take some time depending on your hardware.*
    ```bash
    python preprocess_shanghaitech.py
    ```
    This will create `.h5` files in `data/ShanghaiTech/part_A/train_data/ground_truth`.

## Training the Model

To train the model from scratch:

```bash
python train.py
```

- **Configuration**: You can adjust `EPOCHS`, `BATCH_SIZE`, and `LR` (learning rate) in `train.py`.
- **Output**: Trained models are saved to the `saved_models/` directory (e.g., `saved_models/csrnet_epoch_1.pth`).
- **Note**: The default training script runs for 1 epoch. Increase `EPOCHS` in `train.py` for better performance (typically 20-50 epochs).

## Inference

### 1. Command Line Interface (CLI)
To run inference on a single image:

```bash
python inference.py <path_to_image>
```

**Optional Arguments:**
- `--model`: Path to a specific trained model file.
    - Default: Tries to load `saved_models/csrnet_epoch_10.pth` or the latest model in `saved_models/`.

**Example:**
```bash
python inference.py my_crowd_image.jpg
```
*Output*: The script calculates the count and saves a visualization as `inference_result.png`.

### 2. Web Application
To start the web interface:

```bash
python app.py
```

- Access the app at `http://localhost:5000`.
- Upload an image to get the crowd count and a heatmap visualization.

## Project Structure

- `app.py`: Flask web application entry point.
- `train.py`: Script to train the CSRNet model.
- `inference.py`: CLI script for inference.
- `download_data.py`: Helper to download the dataset.
- `preprocess_shanghaitech.py`: Generates density maps from ground truth.
- `src/`: Contains source code for `model.py` (CSRNet architecture) and `dataset.py` (DataLoader).
- `saved_models/`: Directory where trained models are saved.
- `static/` & `templates/`: Flask frontend assets.

## Troubleshooting

- **Model not found**: Ensure you have run `train.py` or placed a pre-trained model in `saved_models/`.
- **CUDA Out of Memory**: If training crashes on GPU, try reducing batch size (already set to 1 for CSRNet usually) or using a smaller backbone/input size (not easily adjustable without code changes).
