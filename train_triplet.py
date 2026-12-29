import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from triplet_loss import HardTripletMarginLoss
from model import VPRFeatureExtractor
from dataset import DynamicVideoDataset

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using execution device: {device}")

# Model & Loss Setup
model = VPRFeatureExtractor(embedding_dim=128).to(device)
criterion = HardTripletMarginLoss(margin=0.3)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-2)

# Training Parameters
MICRO_BATCH_SIZE = 16  # Fits in GPU memory
ACCUMULATION_STEPS = 2  # Simulates batch size = 32 (16 * 2)
NUM_EPOCHS = 20

train_dataset = DynamicVideoDataset(csv_file="dataset.csv", base_video_dir="dataset", split="train")

train_loader = DataLoader(
    train_dataset, batch_size=MICRO_BATCH_SIZE, shuffle=True, drop_last=True
)

print(
    f"🚀 Retraining with Gradient Accumulation (Effective Batch Size = {MICRO_BATCH_SIZE * ACCUMULATION_STEPS})..."
)

for epoch in range(NUM_EPOCHS):
    model.train()
    running_loss = 0.0

    # Zero gradients at the beginning of each epoch
    optimizer.zero_grad()

    for i, (images, labels) in enumerate(train_loader):
        images, labels = images.to(device), labels.to(device)

        # 1. Forward Pass
        embeddings = model(images)

        # 2. Compute Triplet Loss & Scale by Accumulation Steps
        loss = criterion(embeddings, labels)
        scaled_loss = loss / ACCUMULATION_STEPS

        # 3. Backward Pass (Accumulates Gradients in Tensors)
        if loss.item() > 0:
            scaled_loss.backward()

        # 4. Step Optimizer only after ACCUMULATION_STEPS micro-batches
        if (i + 1) % ACCUMULATION_STEPS == 0 or (i + 1) == len(train_loader):
            # Optional: Clip gradients to prevent exploding gradients
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            # Update weights and clear accumulated gradients
            optimizer.step()
            optimizer.zero_grad()

        running_loss += loss.item()

    avg_loss = running_loss / len(train_loader)
    print(f"Epoch [{epoch+1}/{NUM_EPOCHS}] - Average Triplet Loss: {avg_loss:.4f}")

# Save re-trained model weights
torch.save(model.state_dict(), "vpr_triplet_gradacc.pth")
print("✅ Saved retrained model to 'vpr_triplet_gradacc.pth'!")