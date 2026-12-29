import torch
import torch.nn as nn

class MultiSimilarityLoss(nn.Module):
    def __init__(self, alpha=2.0, beta=40.0, base=0.5):
        super(MultiSimilarityLoss, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.base = base

    def forward(self, embeddings, labels):
        # 1. Compute the similarity matrix (cosine similarity)
        # Because descriptors are L2 normalized, matmul gives cosine similarity
        similarity_matrix = torch.matmul(embeddings, embeddings.t())
        batch_size = embeddings.size(0)
        
        loss = 0.0
        count = 0
        
        # 2. Iterate through each sample anchor in the batch
        for i in range(batch_size):
            label = labels[i]
            
            # Mask to find positive pairs (same place_id, excluding self)
            pos_mask = (labels == label)
            pos_mask[i] = False 
            
            # Mask to find negative pairs (different place_id)
            neg_mask = (labels != label)
            
            pos_sims = similarity_matrix[i][pos_mask]
            neg_sims = similarity_matrix[i][neg_mask]
            
            if len(pos_sims) == 0 or len(neg_sims) == 0:
                continue
                
            # 3. Online Mining: Select only informative pairs
            # Hard negative mining: Negatives that have a similarity higher than the easiest positive
            hard_neg_mask = neg_sims > (torch.max(pos_sims) - self.base)
            # Hard positive mining: Positives that have a similarity lower than the hardest negative
            hard_pos_mask = pos_sims < (torch.min(neg_sims) + self.base)
            
            pos_sims = pos_sims[hard_pos_mask]
            neg_sims = neg_sims[hard_neg_mask]
            
            if len(pos_sims) == 0 or len(neg_sims) == 0:
                continue
                
            # 4. Compute Log-Sum-Exp for both positive and negative mined sets
            loss_pos = (1.0 / self.alpha) * torch.log(1 + torch.sum(torch.exp(-self.alpha * (pos_sims - self.base))))
            loss_neg = (1.0 / self.beta) * torch.log(1 + torch.sum(torch.exp(self.beta * (neg_sims - self.base))))
            
            loss += loss_pos + loss_neg
            count += 1
            
        return loss / count if count > 0 else torch.tensor(0.0, requires_grad=True, device=embeddings.device)