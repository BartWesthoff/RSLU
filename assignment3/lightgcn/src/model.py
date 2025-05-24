import torch
import torch.nn as nn
import torch.nn.functional as F

# ========= Model ========= #
class LightGCN(nn.Module):
    def __init__(self, n_users, n_items, emb_dim, n_layers):
        super().__init__()
        self.user_embedding = nn.Embedding(n_users, emb_dim)
        self.item_embedding = nn.Embedding(n_items, emb_dim)
        self.n_layers = n_layers

    def forward(self, edge_index, edge_weight):
        x = torch.cat([self.user_embedding.weight, self.item_embedding.weight], dim=0)
        all_emb = [x]
        adj = torch.sparse_coo_tensor(edge_index, edge_weight, (x.size(0), x.size(0)))
        for _ in range(self.n_layers):
            x = torch.sparse.mm(adj, x)
            # x = F.normalize(x, dim=1)  
            all_emb.append(x)
        final = torch.stack(all_emb, dim=1).mean(dim=1)
        return final[:self.user_embedding.num_embeddings], final[self.user_embedding.num_embeddings:]