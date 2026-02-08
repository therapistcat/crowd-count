import h5py
import scipy.io as io
import PIL.Image as Image
import numpy as np
import os
import glob
from matplotlib import pyplot as plt
import scipy.spatial
import scipy.ndimage
from tqdm import tqdm
import torch

def gaussian_filter_density(gt):
    density = np.zeros(gt.shape, dtype=np.float32)
    gt_count = np.count_nonzero(gt)
    if gt_count == 0:
        return density

    pts = np.array(list(zip(np.nonzero(gt)[1], np.nonzero(gt)[0])))
    leafsize = 2048
    # build kdtree
    tree = scipy.spatial.KDTree(pts.copy(), leafsize=leafsize)
    # query kdtree
    distances, locations = tree.query(pts, k=4)

    print('generate density...')
    for i, pt in enumerate(pts):
        pt2d = np.zeros(gt.shape, dtype=np.float32)
        pt2d[pt[1], pt[0]] = 1.
        if gt_count > 1:
            sigma = (distances[i][1] + distances[i][2] + distances[i][3]) * 0.1
        else:
            sigma = np.average(np.array(gt.shape)) / 2. / 2.  # case: 1 point
        density += scipy.ndimage.gaussian_filter(pt2d, sigma, mode='constant')
    print('done.')
    return density

def generate_density_maps(root_path):
    # root_path example: ./data/ShanghaiTech/part_A/train_data
    
    img_path = os.path.join(root_path, 'images')
    gt_path_mat = os.path.join(root_path, 'ground-truth')
    gt_path_h5 = os.path.join(root_path, 'ground_truth') # New folder with underscore
    
    if not os.path.exists(gt_path_h5):
        os.makedirs(gt_path_h5)
        
    img_list = glob.glob(os.path.join(img_path, '*.jpg'))
    
    for img_file in tqdm(img_list):
        # Image name: IMG_1.jpg -> GT_IMG_1.mat
        basename = os.path.basename(img_file)
        name_no_ext = os.path.splitext(basename)[0]
        mat_name = "GT_" + name_no_ext + ".mat"
        mat_file = os.path.join(gt_path_mat, mat_name)
        
        if not os.path.exists(mat_file):
            print(f"Warning: {mat_file} not found")
            continue
            
        # Load image to get shape
        try:
            img = Image.open(img_file).convert('RGB')
        except:
            print(f"Error opening {img_file}")
            continue
            
        # Load Mat file
        mat = io.loadmat(mat_file)
        # Verify exact path to coordinates based on inspection
        # image_info[0][0][0][0][0]
        points = mat['image_info'][0][0][0][0][0]
        
        # Create k = np.zeros((img_height, img_width))
        k = np.zeros((img.size[1], img.size[0]))
        
        for i in range(0, len(points)):
            if int(points[i][1]) < img.size[1] and int(points[i][0]) < img.size[0]:
                k[int(points[i][1]), int(points[i][0])] = 1
                
        # Generate density map
        # Optimization: for ShanghaiTech Part A, density generation can be slow due to high count.
        # We'll use the adapted function.
        k = gaussian_filter_density(k)
        
        # Save to H5
        with h5py.File(os.path.join(gt_path_h5, name_no_ext + '.h5'), 'w') as hf:
                hf['density'] = k

if __name__ == "__main__":
    # Process Part A Train Data
    root = './data/ShanghaiTech/part_A/train_data'
    print(f"Processing {root}")
    generate_density_maps(root)
