import os
import pickle
from glob import glob
from natsort import natsorted
import h5py
from tqdm import tqdm

PKL_FOLDER = "ISH-News/corrected_pose_no_sub_one_min_splits"
output_hdf5 = PKL_FOLDER.rstrip("/") + ".h5"

pkl_files = natsorted(glob(PKL_FOLDER + "/**/*.pkl", recursive=True))
print(f"Found {len(pkl_files)} pkl files in {PKL_FOLDER}")

os.makedirs(os.path.dirname(output_hdf5), exist_ok=True)
print(f"Writing output to {output_hdf5}")

hf = h5py.File(output_hdf5, "w")
hf_keypoints = hf.create_group("keypoints")
hf_visibility = hf.create_group("visibility")

dataset_names = set()
for pkl_file in tqdm(pkl_files, desc="Converting..."):
    # Read filename from path
    dataset_name = os.path.splitext(os.path.basename(pkl_file))[0]
    if dataset_name in dataset_names:
        raise RuntimeError(f"Filename {dataset_name} appears more than once")
    dataset_names.add(dataset_name)

    # Load data and save into h5
    pose_data = pickle.load(open(pkl_file, "rb"))
    hf_keypoints.create_dataset(dataset_name, data=pose_data["keypoints"])
    hf_visibility.create_dataset(dataset_name, data=pose_data["confidences"])

hf.close()