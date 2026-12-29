import os
import shutil
import pandas as pd
#take real, static validation photos from dataset/val, copy them into the processed output directory processed_images/val,
#  and update dataset.csv with the new validation records while maintaining consistent place_id mappings with your training set.
def process_static_val_photos(csv_path="dataset.csv", src_base="dataset/val", dest_base="processed_images/val"):
    if not os.path.exists(csv_path):
        print("Error: dataset.csv not found! Run your training setup first.")
        return

    # Load existing CSV data and keep your training rows safe
    df = pd.read_csv(csv_path)
    df = df[df['split'] == 'train']

    # Map your classes to their numerical place_ids from training
    train_df = df.copy()
    # Normalize paths for mapping
    train_df['class_name'] = train_df['image_path'].apply(lambda x: x.replace('\\', '/').split('/')[1] if '/' in x or '\\' in x else '')
    class_to_id = dict(zip(train_df['class_name'], train_df['place_id']))

    if not os.path.exists(src_base):
        print(f"Error: Source directory {src_base} does not exist.")
        return

    new_rows = []
    print("Parsing static validation photos...")

    # Loop through class folders inside dataset/val
    for class_name in os.listdir(src_base):
        src_class_dir = os.path.join(src_base, class_name)
        if not os.path.isdir(src_class_dir):
            continue

        # Get the class numerical ID match
        place_id = class_to_id.get(class_name)
        if place_id is None:
            place_id = max(class_to_id.values()) + 1 if class_to_id else 0
            class_to_id[class_name] = place_id

        # Make sure the target folder inside processed_images/val exists
        dest_class_dir = os.path.join(dest_base, class_name)
        os.makedirs(dest_class_dir, exist_ok=True)

        for filename in os.listdir(src_class_dir):
            if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                src_file = os.path.join(src_class_dir, filename)
                dest_file = os.path.join(dest_class_dir, filename)

                # Copy photo to the processed_images folder where evaluate.py looks
                shutil.copy2(src_file, dest_file)

                # Use standard Unix relative path for the CSV
                relative_csv_path = f"val/{class_name}/{filename}"
                new_rows.append({
                    "image_path": relative_csv_path,
                    "place_id": place_id,
                    "split": "val"
                })

    if len(new_rows) == 0:
        print("No photos found! Double check your folder names inside dataset/val.")
        return

    # Merge everything together and save
    new_df = pd.DataFrame(new_rows)
    updated_df = pd.concat([df, new_df], ignore_index=True)
    updated_df.to_csv(csv_path, index=False)
    
    print(f"✅ Successfully processed and registered {len(new_df)} validation photos into dataset.csv!")

if __name__ == "__main__":
    process_static_val_photos()