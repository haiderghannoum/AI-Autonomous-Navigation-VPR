import os
import cv2
import pandas as pd
#scan raw video files stored in class folders across train and val directories,
#  extract evenly spaced image frames from each video, save them as .jpg image files on disk,
#  and build a unified dataset.csv tracking metadata file that maps each image path to its target place_id
def extract_frames_from_dataset(root_dir="dataset", output_dir="processed_images", frames_per_video=30):
    """
    Scans dataset/train and dataset/val, extracts distinct frames from videos,
    and maps them to a unique place_id inside a CSV metadata file.
    """
    csv_data = []
    # We map each unique class folder name to a unique integer ID
    place_id_mapping = {}
    place_counter = 0

    # Process both train and val sets
    for split in ['train', 'val']:
        split_path = os.path.join(root_dir, split)
        if not os.path.exists(split_path):
            continue
            
        print(f"Processing split: {split}...")

        # Loop through each location class folder (class1, class2, etc.)
        for class_name in sorted(os.listdir(split_path)):
            class_path = os.path.join(split_path, class_name)
            if not os.path.isdir(class_path):
                continue

            # Assign a unique structural place_id for this physical location
            if class_name not in place_id_mapping:
                place_id_mapping[class_name] = place_counter
                place_counter += 1
            
            current_place_id = place_id_mapping[class_name]

            # Look through all video files inside this location's class folder
            for video_file in os.listdir(class_path):
                if not video_file.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
                    continue

                video_path = os.path.join(class_path, video_file)
                cap = cv2.VideoCapture(video_path)
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                
                if total_frames <= 0:
                    continue

                # Calculate an even step interval so we sample various points of the video track
                step = max(1, total_frames // frames_per_video)
                
                # Make a destination folder for frames
                dest_folder = os.path.join(output_dir, split, class_name)
                os.makedirs(dest_folder, exist_ok=True)

                frame_count = 0
                while cap.isOpened() and frame_count < frames_per_video:
                    frame_idx = frame_count * step
                    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                    ret, frame = cap.read()
                    
                    if not ret:
                        break

                    # Name frame based on the source video identity
                    frame_name = f"{os.path.splitext(video_file)[0]}_f{frame_idx}.jpg"
                    relative_img_path = os.path.join(split, class_name, frame_name)
                    full_output_path = os.path.join(output_dir, relative_img_path)

                    # Save image file spatially
                    cv2.imwrite(full_output_path, frame)

                    # Append metadata properties for data loader target
                    csv_data.append({
                        "image_path": relative_img_path,
                        "place_id": current_place_id,
                        "split": split
                    })
                    frame_count += 1

                cap.release()

    # Save tracking dataframe to project root folder
    df = pd.DataFrame(csv_data)
    df.to_csv("dataset.csv", index=False)
    print(f"Extraction Completed! Created 'dataset.csv' with {len(df)} total frame descriptors.")
    print(f"Total unique locations indexed: {place_counter}")

if __name__ == "__main__":
    extract_frames_from_dataset()