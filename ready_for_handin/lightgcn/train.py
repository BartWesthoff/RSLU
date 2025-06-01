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
TRAIN_PATH = "data/train.csv"
MODEL_PATH = "lightgcn/lightgcn_model2.pt"
EMB_DIM = 128
N_LAYERS = 3
BATCH_SIZE = 2048
EPOCHS = 500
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

    return edge_index, n_users, n_items, user_pos_dict, user_map, item_map


def split_data(edge_index, n_users, n_items, val_ratio=0.1):
    user_interactions = defaultdict(list)

    for u, i in zip(edge_index[0].tolist(), edge_index[1].tolist()):
        if u < n_users and i >= n_users:
            item = int(i) - n_users
            user_interactions[int(u)].append(item)

    user_pos_train, user_pos_val = defaultdict(set), defaultdict(set)
    for u, items in user_interactions.items():
        if len(items) == 1:
            user_pos_train[u].add(items[0])
            continue
        n_val = max(1, int(len(items) * val_ratio))
        val = set(random.sample(items, n_val))
        train = set(items) - val
        user_pos_train[u].update(train)
        user_pos_val[u].update(val)

    train_edges = []
    for u, items in user_pos_train.items():
        for i in items:
            train_edges.append([u, i + n_users])
            train_edges.append([i + n_users, u])
    edge_index_train = torch.tensor(train_edges, dtype=torch.long).t()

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
            # x = F.normalize(x, dim=1)  
            all_emb.append(x)
        final = torch.stack(all_emb, dim=1).mean(dim=1)
        return final[:self.user_embedding.num_embeddings], final[self.user_embedding.num_embeddings:]


# ========= Training ========= #
def bpr_loss(u_emb, pos_emb, neg_emb):
    pos_score = (u_emb * pos_emb).sum(dim=1)
    neg_score = (u_emb * neg_emb).sum(dim=1)
    return -F.logsigmoid(pos_score - neg_score).mean()


def train():
    edge_index_train, n_users, n_items, user_pos_train, user2idx, item2idx = load_data()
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
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        users, pos, neg = sample_batch(user_pos_train, n_users, n_items, BATCH_SIZE)
        u_emb, i_emb = model(data.edge_index, data.edge_weight)
        u_vec = u_emb[torch.LongTensor(users).to(DEVICE)]
        p_vec = i_emb[torch.LongTensor(pos).to(DEVICE)]
        n_vec = i_emb[torch.LongTensor(neg).to(DEVICE)]

        before = model.user_embedding.weight.clone().detach().cpu()

        optimizer.zero_grad()
        loss = bpr_loss(u_vec, p_vec, n_vec)
        
        loss.backward()
        
        optimizer.step()
        after = model.user_embedding.weight.clone().detach().cpu()
        print("Sum of absolute differences in user emb:", (before - after).abs().sum())
        print("Epoch", epoch,
            "User emb std:", model.user_embedding.weight.std().item(),
            "Item emb std:", model.item_embedding.weight.std().item())
        print(f"Epoch {epoch}: Loss = {loss.item():.4f}")

    print("User emb stats:", model.user_embedding.weight.mean().item(), model.user_embedding.weight.std().item())
    print("Item emb stats:", model.item_embedding.weight.mean().item(), model.item_embedding.weight.std().item())


    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")

    import pickle
    with open("RS/assignment3/lightgcn/user2idx.pkl", "wb") as f:
        pickle.dump(user2idx, f)
    with open("RS/assignment3/lightgcn/item2idx.pkl", "wb") as f:
        pickle.dump(item2idx, f)

    print("user2idx:", list(user2idx.items())[:5])
    print("item2idx:", list(item2idx.items())[:5])


if __name__ == "__main__":
    train()