import scipy.io as io
import os

def inspect_mat():
    path = "./data/ShanghaiTech/part_A/train_data/ground-truth/GT_IMG_1.mat"
    if not os.path.exists(path):
        print(f"File not found: {path}")
        return

    mat = io.loadmat(path)
    print("Keys:", mat.keys())
    
    for key in mat:
        if not key.startswith('__'):
            print(f"Key: {key}, Type: {type(mat[key])}, Shape: {mat[key].shape}")
            if key == 'image_info':
                 print("image_info content:", mat[key])
                 print("image_info[0][0][0][0][0] shape:", mat[key][0][0][0][0][0].shape)

if __name__ == "__main__":
    inspect_mat()
