import os

def rename_files(img_dir, label_dir):
    files = os.listdir(img_dir)

    for idx, file in enumerate(files):
        if not file.lower().endswith(('.jpg', '.png', '.jpeg')):
            continue

        new_name = f"image_{idx:04d}.jpg"

        old_img_path = os.path.join(img_dir, file)
        new_img_path = os.path.join(img_dir, new_name)

        # rename image
        os.rename(old_img_path, new_img_path)

        # rename label if exists
        old_label = os.path.splitext(file)[0] + ".txt"
        old_label_path = os.path.join(label_dir, old_label)

        new_label_path = os.path.join(label_dir, new_name.replace(".jpg", ".txt"))

        if os.path.exists(old_label_path):
            os.rename(old_label_path, new_label_path)

    print("Renaming completed!")

# 🔥 Run for train and valid
rename_files("vehicle_dataset/train/images", "vehicle_dataset/train/labels")
rename_files("vehicle_dataset/valid/images", "vehicle_dataset/valid/labels")