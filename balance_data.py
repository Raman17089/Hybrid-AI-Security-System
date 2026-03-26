import os, shutil, random, splitfolders

aligned_root = r"D:\Security_Project\dataset_aligned"
final_root = r"D:\Security_Project\dataset_final"
temp_root = r"D:\Security_Project\dataset_temp"

print("--- PHASE 2: BALANCING AND SPLITTING ---")
folders = [f for f in os.listdir(aligned_root) if os.path.isdir(os.path.join(aligned_root, f))]
min_count = min([len(os.listdir(os.path.join(aligned_root, f))) for f in folders])

if os.path.exists(temp_root): shutil.rmtree(temp_root)
for folder in folders:
    src_path, dst_path = os.path.join(aligned_root, folder), os.path.join(temp_root, folder)
    os.makedirs(dst_path)
    for img in random.sample(os.listdir(src_path), min_count):
        shutil.copy(os.path.join(src_path, img), os.path.join(dst_path, img))

splitfolders.ratio(temp_root, output=final_root, seed=1337, ratio=(0.8, 0.1, 0.1))
shutil.rmtree(temp_root) 
print("SUCCESS: Data Balanced and Split 80/10/10.")