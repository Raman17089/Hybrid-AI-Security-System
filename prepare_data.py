import cv2, os, sys, face_recognition

input_root = r"D:\Security_Project\dataset_raw"
output_root = r"D:\Security_Project\dataset_aligned"
IMG_SIZE = (112, 112)

print("--- PHASE 1: DUAL-ENGINE SPATIAL NORMALIZATION ---")

# Secondary Haar Failsafe
cascade_alt2 = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_alt2.xml')

def extract_and_pad_face(img):
    h_img, w_img = img.shape[:2]
    rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # 1. Primary Engine
    face_locations = face_recognition.face_locations(rgb_img)

    if len(face_locations) > 0:
        top, right, bottom, left = face_locations[0]
    else:
        # 2. Secondary Engine
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = cascade_alt2.detectMultiScale(gray, 1.1, 4)
        if len(faces) > 0:
            (x, y, w, h) = max(faces, key=lambda f: f[2] * f[3])
            top, right, bottom, left = y, x+w, y+h, x
        else:
            # 3. Ultimate Failsafe (For fully covered faces)
            crop_size = min(w_img, h_img) // 2
            center_x, center_y = w_img // 2, h_img // 2
            top, bottom = max(0, center_y - crop_size), min(h_img, center_y + crop_size)
            left, right = max(0, center_x - crop_size), min(w_img, center_x + crop_size)

    # Apply 25% Contextual Padding
    pad_y, pad_x = int((bottom - top) * 0.25), int((right - left) * 0.25)
    new_top, new_bottom = max(0, top - pad_y), min(h_img, bottom + pad_y)
    new_left, new_right = max(0, left - pad_x), min(w_img, right + pad_x)

    return img[new_top:new_bottom, new_left:new_right]

os.makedirs(output_root, exist_ok=True)
for folder in os.listdir(input_root):
    read_path, save_path = os.path.join(input_root, folder), os.path.join(output_root, folder)
    os.makedirs(save_path, exist_ok=True)
    count = 0
    for img_name in os.listdir(read_path):
        img = cv2.imread(os.path.join(read_path, img_name))
        if img is None: continue 
        cv2.imwrite(os.path.join(save_path, img_name), cv2.resize(extract_and_pad_face(img), IMG_SIZE))
        count += 1
    print(f"Processed {count} images for {folder}")