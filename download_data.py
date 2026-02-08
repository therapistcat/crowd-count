import kagglehub
import shutil
import os
import glob

def download_and_setup():
    print("Downloading dataset...")
    path = kagglehub.dataset_download("tthien/shanghaitech")
    print("Dataset downloaded to:", path)
    
    # Define target directory
    target_dir = os.path.join(os.path.dirname(__file__), 'data')
    
    # Create target directory if it doesn't exist
    if not os.path.exists(target_dir):
        os.makedirs(target_dir)

    # The dataset structure from kagglehub might vary, let's copy the contents
    # We expect 'ShanghaiTech' folder inside the downloaded path
    source_path = os.path.join(path, 'ShanghaiTech')
    
    if os.path.exists(source_path):
        target_path = os.path.join(target_dir, 'ShanghaiTech')
        if os.path.exists(target_path):
            print(f"Target path {target_path} already exists. Removing it to refresh...")
            shutil.rmtree(target_path)
            
        print(f"Copying from {source_path} to {target_path}...")
        shutil.copytree(source_path, target_path)
        print("Dataset setup complete.")
    else:
        print(f"Error: Could not find 'ShanghaiTech' directory in {path}")
        print("Contents of download directory:")
        print(os.listdir(path))

if __name__ == "__main__":
    download_and_setup()
