import os
import random
import cv2
import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as T
#dynamically read raw .mp4 video clips from disk, sample random video frames on-the-fly,apply image transformations, 
# and return tensor-formatted image-label pairs ready for model training or evaluation.
class DynamicVideoDataset(Dataset):
    def __init__(self, csv_file="dataset.csv", base_video_dir="dataset", split="train"):
        self.base_video_dir = base_video_dir
        self.split = split
        
        # Read paths from our tracked CSV file
        df = pd.read_csv(csv_file)
        
        # Isolate either train or val entries
        self.data_entries = df[df['split'] == self.split].reset_index(drop=True)
        
        # Strict mapping of folder string to class ID
        self.unique_classes = sorted(df['place_id'].unique())
        
        # Define the exact augmentations you requested (Saturation, Brightness, Light, Rotation)
        # Define the exact augmentations you requested (Saturation, Brightness, Light, Rotation)
        if self.split == "train":
            self.transform = T.Compose([
                T.Resize((320, 320)),
                T.RandomRotation(degrees=4),                                 # Gentler tilt (reduced from 10)
                T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2), # Softened shifts (reduced from 0.4)
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
        else:
            # Keep validation clean and pristine for honest evaluation
            self.transform = T.Compose([
                T.Resize((320, 320)),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])

    def __len__(self):
        # We simulate 200 dynamic steps per epoch to ensure deep coverage of the videos
        return 200 if self.split == "train" else len(self.data_entries)

    def __getitem__(self, idx):
        if self.split == "train":
            # Pick a random row index integer, then fetch using .iloc
            random_idx = random.randint(0, len(self.data_entries) - 1)
            entry = self.data_entries.iloc[random_idx]
        else:
            entry = self.data_entries.iloc[idx]
            
        place_id = int(entry['place_id'])
        
        # Reconstruct path to raw .mp4 clip inside dataset/train/classX/
        rel_path = entry['image_path'].replace('\\', '/').split('/')
        if len(rel_path) >= 2:
            class_folder = rel_path[1]
        else:
            class_folder = f"class{place_id + 1}"
            
        # Point directly to the video files shown in your file explorer tree
        video_folder = os.path.join(self.base_video_dir, self.split, class_folder)
        
        if not os.path.exists(video_folder):
            raise FileNotFoundError(f"Missing video directory: {video_folder}")
            
        video_files = [f for f in os.listdir(video_folder) if f.lower().endswith('.mp4')]
        if not video_files:
            raise FileNotFoundError(f"No .mp4 files found inside {video_folder}")
            
        video_path = os.path.join(video_folder, video_files[0])

        # Open the video via OpenCV to pull a dynamic frame
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if total_frames <= 1:
            cap.release()
            raise ValueError(f"Video file {video_path} is corrupted or empty.")

        # Pick a random frame index (beginning, middle, or end) uniquely per call
        frame_idx = random.randint(0, total_frames - 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        success, frame = cap.read()
        cap.release()
        
        if not success or frame is None:
            img = Image.new("RGB", (320, 320), (0, 0, 0))
        else:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame)

        # Apply your transformations (Rotations, Brightness changes, etc.)
        img_tensor = self.transform(img)
        
        return img_tensor, torch.tensor(place_id, dtype=torch.long)