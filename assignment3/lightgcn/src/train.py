import os
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
from torch_geometric.data import Data
from torch_geometric.utils import degree
from collections import defaultdict

# ========= Configuration ========= #
TRAIN_PATH = "assignment3/data/train.csv"
MODEL_PATH = "assignment3/lightgcn/lightgcn_model2.pt"
EMB_DIM = 64
N_LAYERS = 3
BATCH_SIZE = 8192
EPOCHS = 100
LR = 1e-3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ========= Preprocessing ========= #
def load_data(path=TRAIN_PATH):
    df = pd.read_csv(path)
    assert "user_id" in df.columns and "item_id" in df.columns

    user_map = {u: i for i, u in enumerate(df["user_id"].unique())}
    item_map = {i: j for j, i in enumerate(df["item_id"].unique())}
    df["uid"] = df["user_id"].map(user_map)
    df["iid"] = df["item_id"].map(item_map)

    n_users = len(user_map)
    n_items = len(item_map)

    user_nodes = df["uid"].to_numpy()
    item_nodes = df["iid"].to_numpy()

    # Create bi-directional edges explicitly
    edge_index = torch.LongTensor([
        np.concatenate([user_nodes, item_nodes + n_users]),
        np.concatenate([item_nodes + n_users, user_nodes])
    ])

    user_pos_dict = defaultdict(set)
    for u, i in zip(user_nodes, item_nodes):  # 0-based embedding idx
        user_pos_dict[u].add(i)

    return edge_index, n_users, n_items, user_pos_dict


def split_data(edge_index, n_users, n_items, val_ratio=0.1):
    user_interactions = defaultdict(list)
    for u, i in zip(edge_index[0], edge_index[1]):
        user_interactions[int(u)].append(int(i) - n_users)

    user_pos_train = defaultdict(set)
    user_pos_val = defaultdict(set)

    for u, items in user_interactions.items():
        if len(items) == 1:
            user_pos_train[u].update(items)
            continue

        n_val = max(1, int(len(items) * val_ratio))
        val_items = set(random.sample(items, n_val))
        train_items = set(items) - val_items

        user_pos_train[u].update(train_items)
        user_pos_val[u].update(val_items)

    train_edges = [(u, i + n_users) for u, items in user_pos_train.items() for i in items]
    edge_index_train = np.array(train_edges, dtype=np.int64).T

    return edge_index_train, user_pos_train, user_pos_val


def sample_batch(user_pos, n_users, n_items, batch_size):
    valid_users = [u for u in user_pos if len(user_pos[u]) > 0]
    users = np.random.choice(valid_users, size=batch_size)
    pos_items = []
    neg_items = []

    for u in users:
        pos = random.choice(list(user_pos[u]))  
        while True:
            neg = random.randint(0, n_items - 1)
            if neg not in user_pos[u]:    
                break
        pos_items.append(pos)
        neg_items.append(neg)

    return users, pos_items, neg_items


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
            x = F.normalize(x, dim=1)  
            all_emb.append(x)
        final = torch.stack(all_emb, dim=1).mean(dim=1)
        return final[:self.user_embedding.num_embeddings], final[self.user_embedding.num_embeddings:]


# ========= Training ========= #
def bpr_loss(u_emb, pos_emb, neg_emb):
    pos_score = (u_emb * pos_emb).sum(dim=1)
    neg_score = (u_emb * neg_emb).sum(dim=1)
    return -F.logsigmoid(pos_score - neg_score).mean()


def train():
    edge_index_train, n_users, n_items, user_pos_train = load_data() 
    # edge_index_train, user_pos_train, _ = split_data(edge_index_train, n_users, n_items) # Comment out if you want to train on the full trainset

    edge_index = torch.LongTensor(edge_index_train)
    deg = degree(edge_index[0], num_nodes=n_users + n_items)
    inv_sqrt = deg.pow(-0.5)
    inv_sqrt[torch.isinf(inv_sqrt)] = 0
    norm = inv_sqrt[edge_index[0]] * inv_sqrt[edge_index[1]]

    data = Data(
        num_nodes=n_users + n_items,
        edge_index=edge_index,
        edge_weight=norm
    ).to(DEVICE)

    model = LightGCN(n_users, n_items, EMB_DIM, N_LAYERS).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    # print("Graph density check:")
    # print(f"Number of users: {n_users}, Number of items: {n_items}")
    # print(f"Total edges: {edge_index.size(1)}")
    # print(f"Average degree per node: {edge_index.size(1) / (n_users + n_items):.4f}")
    # print(f"Zero-degree nodes: {(deg == 0).sum().item()}")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        users, pos, neg = sample_batch(user_pos_train, n_users, n_items, BATCH_SIZE)
        u_emb, i_emb = model(data.edge_index, data.edge_weight)
        u_vec = u_emb[torch.LongTensor(users).to(DEVICE)]
        p_vec = i_emb[torch.LongTensor(pos).to(DEVICE)]
        n_vec = i_emb[torch.LongTensor(neg).to(DEVICE)]

        loss = bpr_loss(u_vec, p_vec, n_vec)
        optimizer.zero_grad()
        
        # Compute scores for diagnostics
        pos_score = (u_vec * p_vec).sum(dim=1)
        neg_score = (u_vec * n_vec).sum(dim=1)
        print(f"Epoch {epoch}")
        print(f"Avg pos score: {pos_score.mean().item():.4f}")
        print(f"Avg neg score: {neg_score.mean().item():.4f}")
        print(f"Loss: {loss.item():.4f}")

        loss.backward()
        print(f"User emb grad norm: {model.user_embedding.weight.grad.norm().item():.4f}")
        print(f"Item emb grad norm: {model.item_embedding.weight.grad.norm().item():.4f}")
        
        optimizer.step()
        print(f"Epoch {epoch}: Loss = {loss.item():.4f}")
        print(f"User {users[0]} — Pos: {pos[0]}, Neg: {neg[0]}, Pos ∈ user_pos?: {pos[0] in user_pos_train[users[0]]}")

    print("User emb stats:", model.user_embedding.weight.mean().item(), model.user_embedding.weight.std().item())
    print("Item emb stats:", model.item_embedding.weight.mean().item(), model.item_embedding.weight.std().item())


    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    train()
