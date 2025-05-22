import os
import random
import torch
import math
import optuna
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
from torch_geometric.data import Data
from torch_geometric.utils import degree
from collections import defaultdict

# Configuration
TRAIN_PATH = "RS/assignment3/data/train.csv"
MODEL_PATH = "RS/assignment3/lightgcn/lightgcn_model2.pt"
EMB_DIM = 64
N_LAYERS = 3
BATCH_SIZE = 8192
EPOCHS = 300
LR = 1e-3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Preprocessing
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


# Model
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


# Training
@torch.no_grad()
def fast_recall(model, data, user_pos_val, n_items, device,
                K=10, usr_sample=1000, neg_pool=500):
    model.eval()
    u_emb, i_emb = model(data.edge_index.to(device),
                         data.edge_weight.to(device))

    # sample a subset of users
    users = random.sample(list(user_pos_val), min(usr_sample, len(user_pos_val)))
    recs = []

    for u in users:
        true_items = user_pos_val[u]
        if not true_items:
            continue

        # build small candidate pool
        negs = random.sample([i for i in range(n_items) if i not in true_items], neg_pool)
        pool = list(true_items) + negs

        # compute scores
        scores = u_emb[u].unsqueeze(0) @ i_emb[pool].T  # (1 × P)
        topk_inds = scores.topk(K, dim=1).indices.squeeze(0).cpu().tolist()
        # now topk_inds is a flat list of ints

        # compute recall
        hits = len(set(topk_inds) & set(true_items))
        recs.append(hits / len(true_items))

    return float(np.mean(recs)) if recs else 0.0

def bpr_loss(u_emb, pos_emb, neg_emb):
    pos_score = (u_emb * pos_emb).sum(dim=1)
    neg_score = (u_emb * neg_emb).sum(dim=1)
    return -F.logsigmoid(pos_score - neg_score).mean()

@torch.no_grad()
def val_bpr_loss(model, data, user_pos_val,
                 n_items, device,
                 batch_size=1024):
    model.eval()
    # pre-move graph to GPU once 
    data = Data(
        num_nodes=data.num_nodes,
        edge_index=data.edge_index.to(device),
        edge_weight=data.edge_weight.to(device),
    )
    u_emb, i_emb = model(data.edge_index, data.edge_weight)

    # define your real validation users 
    valid_users = list(user_pos_val.keys())
    num_batches = math.ceil(len(valid_users) / batch_size)
    losses = []

    for b in range(num_batches):
        # sample *distinct* slice of users instead of pure random:
        batch_users = valid_users[b * batch_size : (b + 1) * batch_size]
        # For each user pick one pos & one neg:
        pos, neg = [], []
        for u in batch_users:
            # guaranteed at least one pos by construction
            pi = random.choice(list(user_pos_val[u]))
            # sample a neg not in the set
            while True:
                ni = random.randint(0, n_items - 1)
                if ni not in user_pos_val[u]:
                    break
            pos.append(pi)
            neg.append(ni)

        u_t = torch.LongTensor(batch_users).to(device)
        p_t = torch.LongTensor(pos).to(device)
        n_t = torch.LongTensor(neg).to(device)

        losses.append(
            bpr_loss(u_emb[u_t], i_emb[p_t], i_emb[n_t]).item()
        )

    return sum(losses) / len(losses)

def objective(trial):
    # Suggest hyperparameters
    emb_dim  = trial.suggest_categorical("emb_dim", [32, 64, 128])
    lr       = trial.suggest_loguniform("lr", 1e-4, 1e-2)
    n_layers = trial.suggest_int("n_layers", 1, 4)

    # Prepare data & model
    edge_index, n_users, n_items, user_pos = load_data()
    edge_index_train, user_pos_train, user_pos_val = split_data(
        edge_index, n_users, n_items, val_ratio=0.1
    )

    # Build PyG Data and precompute norm
    edge = torch.LongTensor(edge_index_train)
    deg = degree(edge[0], num_nodes=n_users + n_items)
    inv_sqrt = deg.pow(-0.5)
    inv_sqrt[torch.isinf(inv_sqrt)] = 0
    norm = inv_sqrt[edge[0]] * inv_sqrt[edge[1]]
    data = Data(
        num_nodes=n_users + n_items,
        edge_index=edge.to(DEVICE),
        edge_weight=norm.to(DEVICE)
    )

    model = LightGCN(n_users, n_items, emb_dim, n_layers).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val = float("inf")
    EPOCHS = 19
    for epoch in range(1, EPOCHS + 1):
        # Train step
        model.train()
        users, pos, neg = sample_batch(user_pos_train, n_users, n_items, BATCH_SIZE)
        users_t = torch.tensor(users, dtype=torch.long, device=DEVICE)
        pos_t   = torch.tensor(pos,   dtype=torch.long, device=DEVICE)
        neg_t   = torch.tensor(neg,   dtype=torch.long, device=DEVICE)

        u_emb, i_emb = model(data.edge_index, data.edge_weight)
        loss = bpr_loss(u_emb[users_t], i_emb[pos_t], i_emb[neg_t])
        optimizer.zero_grad(); loss.backward(); optimizer.step()

        # Validation & pruning report
        val_loss = val_bpr_loss(
            model, data, user_pos_val,
            n_items, DEVICE,
            batch_size=1024
        )
        if epoch <= 19:
            trial.report(loss.item(), epoch)     
        else:
            recall = fast_recall(
                model, data, user_pos_val,
                n_items, DEVICE)
            trial.report(recall, epoch)

        # If the trial is not promising, prune it
        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()

        best_val = min(best_val, val_loss)
        print(f"Epoch {epoch}: Train Loss = {loss.item():.4f} | Val Loss = {val_loss}")

    return best_val


if __name__ == "__main__":
    # Create the study with a pruner
    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=5,   # let a few trials run fully
        n_warmup_steps=3,     # minimum epochs before pruning
        interval_steps=1      # check every epoch
    )
    study = optuna.create_study(
        direction="minimize",
        pruner=pruner,
        sampler=optuna.samplers.TPESampler()
    )
    study.optimize(objective, n_trials=50, timeout=3_600)

    print("Best hyperparameters:", study.best_params)
    print("Best validation BPR loss:", study.best_value)
