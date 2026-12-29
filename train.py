import os
import random
import torch
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader, Sampler
import torchvision.transforms as T

# Import your custom modules that we built
from model import VPRModel
from loss import MultiSimilarityLoss

# --- 1. Custom Dataset Definition ---
class CustomVPRDataset(Dataset):
    def __init__(self, csv_file, img_dir, split='train', transform=None):
        full_df = pd.read_csv(csv_file)
        # Filter rows belonging only to the target split (train or val)
        self.df = full_df[full_df['split'] == split].reset_index(drop=True)
        self.img_dir = img_dir
        self.transform = transform
        
        # Pre-group image indices by place_id for our custom sampler
        self.place_to_indices = self.df.groupby('place_id').indices

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.img_dir, row['image_path'])
        
        image = Image.open(img_path).convert('RGB')
        label = int(row['place_id'])

        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(label, dtype=torch.long)

# --- 2. GSV-Cities Batch Sampler ---
class GSVCitiesSampler(Sampler):
    """
    Ensures every training batch contains a fixed number of unique places,
    with multiple positive frame views for each place.
    """
    def __init__(self, place_to_indices, num_places=4, images_per_place=4):
        # Only keep places that actually have enough frames extracted
        self.place_to_indices = {k: v for k, v in place_to_indices.items() if len(v) >= images_per_place}
        self.num_places = num_places
        self.images_per_place = images_per_place
        self.places_list = list(self.place_to_indices.keys())

    def __iter__(self):
        random.shuffle(self.places_list)
        # Construct batches step by step
        for i in range(0, len(self.places_list) - self.num_places + 1, self.num_places):
            batch_indices = []
            selected_places = self.places_list[i:i + self.num_places]
            for place in selected_places:
                available_indices = self.place_to_indices[place]
                selected_indices = random.sample(list(available_indices), self.images_per_place)
                batch_indices.extend(selected_indices)
            yield batch_indices

    def __len__(self):
        return len(self.places_list) // self.num_places

# --- 3. The Main Training Engine ---
def train_vpr():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using execution device: {device}")

    # GSV-Cities uses 320x320. We add color jitter to handle lighting shifts.
    train_transforms = T.Compose([
        T.Resize((320, 320)),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # Initialize Dataset and Custom Batch Sampler
    train_dataset = CustomVPRDataset(csv_file='dataset.csv', img_dir='processed_images', split='train', transform=train_transforms)
    
    # Adjust num_places if you have fewer unique location folders in total
    num_places_in_batch = min(4, len(train_dataset.place_to_indices))
    sampler = GSVCitiesSampler(train_dataset.place_to_indices, num_places=num_places_in_batch, images_per_place=4)
    
    # Pass the sampler directly to batch_sampler
    train_loader = DataLoader(train_dataset, batch_sampler=sampler, num_workers=2)

    # Instantiate Model, Loss function, and Optimizer
    model = VPRModel(descriptor_dim=1024).to(device)
    criterion = MultiSimilarityLoss().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-3)

    print("Beginning training loop...")
    epochs = 10
    
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        
        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            
            # Extract 1024-dimensional global spatial descriptors
            descriptors = model(images)
            
            # Calculate the multi-similarity loss matrix
            loss = criterion(descriptors, labels)
            
            if torch.isnan(loss):
                continue
                
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
        avg_loss = epoch_loss / len(train_loader) if len(train_loader) > 0 else 0
        print(f"Epoch [{epoch+1}/{epochs}] Completed ---> Average Loss: {avg_loss:.4f}")

    # Save the custom weights
    torch.save(model.state_dict(), "custom_gsv_model.pth")
    print("Training finished! Saved model weights to 'custom_gsv_model.pth'")

if __name__ == "__main__":
    train_vpr()