import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pk_sampler import PKBatchSampler
from triplet_loss import HardTripletMarginLoss
from model import VPRFeatureExtractor
from dataset import DynamicVideoDataset


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# 1. Model with Dual Outputs: Embeddings + Classifier
class VPRHybridModel(nn.Module):
    def __init__(self, num_classes=5, embedding_dim=128):
        super().__init__()
        self.feature_extractor = VPRFeatureExtractor(embedding_dim=embedding_dim)
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def forward(self, x):
        embeddings = self.feature_extractor(x)
        logits = self.classifier(embeddings)
        return embeddings, logits


# 2. Dataset (needed first to know num_classes for the model head)
train_dataset = DynamicVideoDataset(csv_file="dataset.csv", base_video_dir="dataset", split="train")
num_classes = len(train_dataset.unique_classes)

model = VPRHybridModel(num_classes=num_classes, embedding_dim=128).to(device)

# 3. Losses & Optimizer
triplet_criterion = HardTripletMarginLoss(margin=0.3)
ce_criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-2)

# 4. P-K Sampler Setup (P=4 classes, K=4 images = Batch Size 16)
train_labels = [int(entry) for entry in train_dataset.data_entries['place_id'].tolist()]
pk_sampler = PKBatchSampler(labels=train_labels, p=4, k=4)

train_loader = DataLoader(
    train_dataset,
    batch_sampler=pk_sampler  # Use custom P-K sampler
)

# 5. Training Loop
NUM_EPOCHS = 20
print("🚀 Retraining VPR Model with P-K Sampler & Hybrid Loss...")

for epoch in range(NUM_EPOCHS):
    model.train()
    total_loss = 0.0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        embeddings, logits = model(images)

        # Compute combined loss
        loss_triplet = triplet_criterion(embeddings, labels)
        loss_ce = ce_criterion(logits, labels)

        # Total loss balances embedding distance + explicit classification penalty
        loss = loss_triplet + (0.5 * loss_ce)

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    print(f"Epoch [{epoch+1}/{NUM_EPOCHS}] - Combined Loss: {avg_loss:.4f}")

torch.save(model.state_dict(), "vpr_pk_hybrid_model.pth")
print("✅ Saved retrained model to 'vpr_pk_hybrid_model.pth'")
