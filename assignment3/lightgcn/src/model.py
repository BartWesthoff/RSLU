import torch
import torch.nn as nn
import torch.nn.functional as F

class LightGCN(nn.Module):
    def __init__(self, n_users, n_items, embedding_dim, n_layers, edge_index):
        super().__init__()
        self.n_layers = n_layers
        self.embedding_user = nn.Embedding(n_users, embedding_dim)
        self.embedding_item = nn.Embedding(n_items, embedding_dim)
        nn.init.xavier_uniform_(self.embedding_user.weight)
        nn.init.xavier_uniform_(self.embedding_item.weight)

        self.edge_index = edge_index  # (2, num_edges) — COO format
        self.A_norm = self.build_adj(edge_index, n_users + n_items)

    def build_adj(self, edge_index, N):
        row, col = edge_index
        edge_weight = torch.ones(len(row), dtype=torch.float32)
        deg = torch.zeros(N)
        deg.index_add_(0, row, edge_weight)
        deg.index_add_(0, col, edge_weight)
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0

        norm = deg_inv_sqrt[row] * edge_weight * deg_inv_sqrt[col]
        return torch.sparse_coo_tensor(edge_index, norm, (N, N))

    def forward(self):
        all_emb = torch.cat([self.embedding_user.weight, self.embedding_item.weight], dim=0)
        embs = [all_emb]
        for _ in range(self.n_layers):
            all_emb = torch.sparse.mm(self.A_norm, all_emb)
            embs.append(all_emb)
        out_emb = torch.stack(embs, dim=0).mean(0)
        user_emb, item_emb = out_emb[:self.embedding_user.num_embeddings], out_emb[self.embedding_user.num_embeddings:]
        return user_emb, item_emb

    def get_embedding(self, users, items):
        user_emb, item_emb = self.forward()
        return user_emb[users], item_emb[items]

    def bpr_loss(self, users, pos_items, neg_items, lambda_reg=1e-4):
        u_e, pos_e = self.get_embedding(users, pos_items)
        _, neg_e = self.get_embedding(users, neg_items)
        loss = -F.logsigmoid((u_e * pos_e).sum(dim=1) - (u_e * neg_e).sum(dim=1)).mean()
        reg_loss = (u_e.norm(2).pow(2) + pos_e.norm(2).pow(2) + neg_e.norm(2).pow(2)) / 2
        return loss + lambda_reg * reg_loss
