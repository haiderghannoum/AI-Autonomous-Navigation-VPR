import os
import torch
from torch.utils.data import DataLoader
from dataset import DynamicVideoDataset
from model import VPRModel
from loss import MultiSimilarityLoss # Leverages your existing HIAST loss function
# this script acts as the main training execution module for fine-tuning your Visual Place Recognition (VPR) model.
#  Its overall job is to set up hardware acceleration (GPU/CUDA), load pre-trained baseline weights if present, 
# stream dynamic video frame batches using DynamicVideoDataset, pass them through VPRModel, 
# compute distance margins using MultiSimilarityLoss, and optimize the network parameters over 25 epochs before saving updated weights to disk.
def run_advanced_training():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Initializing Dynamic VPR Training Loop on: {device}")

    # 1. Load your dynamic datasets
    train_dataset = DynamicVideoDataset(csv_file="dataset.csv", base_video_dir="dataset", split="train")
    
    # Use a clean Batch Size of 16 to fit perfectly inside your Quadro P2000 5GB VRAM
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, drop_last=True)

    # 2. Re-instantiate model architecture
    model = VPRModel(descriptor_dim=1024).to(device)
    
    # 📥 LOAD EXISTING BASELINE WEIGHTS TO FINE-TUNE
    if os.path.exists("custom_gsv_model.pth"):
        print("📥 Found existing baseline weights! Loading them to fine-tune on top of...")
        model.load_state_dict(torch.load("custom_gsv_model.pth", map_location=device))
    else:
        print("⚠️ Warning: custom_gsv_model.pth not found. Starting training from scratch.")

    # 3. Optimization Setup (Using a smaller learning rate to preserve existing features)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-6, weight_decay=1e-4)
    criterion = MultiSimilarityLoss() 

    epochs = 25 # Increased from 15 to give the model time to master dynamic frames
    print("Beginning advanced training loop with on-the-fly transformations...")
    
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        steps = 0
        
        for batch_imgs, batch_labels in train_loader:
            batch_imgs = batch_imgs.to(device)
            batch_labels = batch_labels.to(device)
            
            optimizer.zero_grad()
            
            # Pass transformed images through the architecture
            descriptors = model(batch_imgs)
            
            # Calculate distance margins via Multi-Similarity criteria
            loss = criterion(descriptors, batch_labels)
            
            if torch.isnan(loss) or loss.item() == 0:
                # Bypass empty minings smoothly
                continue
                
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            steps += 1
            
        avg_loss = epoch_loss / max(steps, 1)
        print(f"Epoch [{epoch+1}/{epochs}] Completed ---> Average Loss: {avg_loss:.4f}")

    # Save the newly upgraded model weights overwriting the old one safely
    torch.save(model.state_dict(), "custom_gsv_model.pth")
    print("🏆 Training finished successfully! Upgraded weights saved to 'custom_gsv_model.pth'")

if __name__ == "__main__":
    run_advanced_training()