# Running Guide: Crowd Counting Project

This guide focuses solely on getting the project up and running quickly.

## Step 1: Install Requirements

Ensure you have Python (3.8+) installed.

```bash
pip install -r requirements.txt
```

## Step 2: Download Data

Use the provided script to download the ShanghaiTech dataset.

```bash
python download_data.py
```
This will download the data to `data/ShanghaiTech`.

## Step 3: Preprocess Data (Important!)

You must generate the ground truth density maps before training can occur.

```bash
python preprocess_shanghaitech.py
```
*Note: This process may take several minutes depending on your CPU speed.*

## Step 4: Train the Model

To train your own model from scratch:

```bash
python train.py
```
This will save a trained model to `saved_models/csrnet_epoch_1.pth`.

## Step 5: Run the Web App

To use the graphical interface for testing:

1.  Run the application:
    ```bash
    python app.py
    ```
2.  Open your browser and navigate to:
    `http://localhost:5000`
3.  Upload an image to get a crowd count and visualize the density map!

## Step 6: Command Line Inference

To run a quick test on an image file without the web interface:

```bash
python inference.py path/to/your/image.jpg
```
The result (including visualization) will be saved as `inference_result.png`.
