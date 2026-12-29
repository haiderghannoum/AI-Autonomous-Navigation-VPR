import torch
import torch.nn as nn
import torch.nn.functional as F


class HardTripletMarginLoss(nn.Module):
    """Batch-Hard Triplet Margin Loss (Vectorized & Gradient-Safe)."""

    def __init__(self, margin=0.3):
        super(HardTripletMarginLoss, self).__init__()
        self.margin = margin

    def forward(self, embeddings, labels):
        # 1. L2 Normalize
        embeddings = F.normalize(embeddings, p=2, dim=1)

        # 2. Pairwise Euclidean Distance Matrix
        dist_matrix = torch.cdist(embeddings, embeddings, p=2)

        # 3. Create boolean masks
        labels_eq = torch.eq(labels.unsqueeze(1), labels.unsqueeze(0))

        # Mask for valid positives: Same class, BUT NOT the anchor itself
        eye = torch.eye(
            len(labels), dtype=torch.bool, device=embeddings.device
        )
        mask_pos = labels_eq & ~eye

        # Mask for valid negatives: Different class
        mask_neg = ~labels_eq

        # 4. Hardest Positive (Max dist where mask_pos is True)
        # Fill non-positive pairs with -inf so max() ignores them
        pos_dists = dist_matrix.clone()
        pos_dists[~mask_pos] = -float("inf")
        hardest_pos, _ = torch.max(pos_dists, dim=1)

        # 5. Hardest Negative (Min dist where mask_neg is True)
        # Fill non-negative pairs with +inf so min() ignores them
        neg_dists = dist_matrix.clone()
        neg_dists[~mask_neg] = float("inf")
        hardest_neg, _ = torch.min(neg_dists, dim=1)

        # 6. Filter valid anchors (must have at least 1 positive and 1 negative in batch)
        valid_anchors = (mask_pos.sum(dim=1) > 0) & (mask_neg.sum(dim=1) > 0)

        if not valid_anchors.any():
            return torch.tensor(
                0.0, requires_grad=True, device=embeddings.device
            )

        # 7. Compute Triplet Loss for valid anchors
        triplet_loss = F.relu(
            hardest_pos[valid_anchors]
            - hardest_neg[valid_anchors]
            + self.margin
        )

        # Return mean over non-zero active triplets
        active_triplets = triplet_loss[triplet_loss > 0]
        if len(active_triplets) > 0:
            return active_triplets.mean()

        return torch.tensor(0.0, requires_grad=True, device=embeddings.device)