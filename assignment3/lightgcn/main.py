import os
import torch
from src.dataset import load_data, sample_batch
from src.model import LightGCN
from evaluate import evaluate
import numpy as np
import random
from tqdm import tqdm
from collections import defaultdict

import torch, platform, os
print("torch:", torch.__version__)
print("cuda runtime reported by torch:", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name())
    
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

def split_data(edge_index, n_users, n_items, val_ratio=0.1):
    user_interactions = defaultdict(list)
    for u, i in zip(edge_index[0], edge_index[1]):
        user_interactions[u].append(i - n_users)

    user_pos_train = defaultdict(set)
    user_pos_val = defaultdict(set)

    for u, items in user_interactions.items():
        if len(items) == 1:               # <- NEW
            user_pos_train[u].update(items)
            continue

        n_val = int(len(items) * val_ratio)
        val_items = set(random.sample(items, n_val))
        train_items = set(items) - val_items
        for i in train_items:
            user_pos_train[u].add(i)
        for i in val_items:
            user_pos_val[u].add(i)

    # Rebuild edge_index for training only
    train_edges = [(u, i + n_users) for u in user_pos_train for i in user_pos_train[u]]
    edge_index_train = np.array(train_edges).T  # shape (2, num_edges)
    return edge_index_train, user_pos_train, user_pos_val

def train_lightgcn(edge_index, n_users, n_items, user_pos_dict,
                   trainable_users,                       #  ← NEW
                   embed_dim=64, n_layers=3, lr=1e-3, reg=1e-4,
                   batch_size=1024, epochs=50):

    model = LightGCN(n_users, n_items, embed_dim, n_layers,
                     edge_index=torch.tensor(edge_index).long()).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    n_batches = len(edge_index[0]) // batch_size
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0

        progress = tqdm(range(n_batches),
                        desc=f"Epoch {epoch:02d}/{epochs}",
                        leave=False, ncols=80)
        for _ in progress:
            # ---- sample a mini-batch ---------------------------------------
            users = np.random.choice(trainable_users, size=batch_size)
            pos_items, neg_items = [], []
            for u in users:
                pos = random.choice(list(user_pos_dict[u]))
                while True:
                    neg = random.randint(0, n_items - 1)
                    if neg not in user_pos_dict[u]:
                        break
                pos_items.append(pos)
                neg_items.append(neg)

            users = torch.as_tensor(users, dtype=torch.long, device=DEVICE)
            pos_items = torch.as_tensor(pos_items, dtype=torch.long, device=DEVICE)
            neg_items = torch.as_tensor(neg_items, dtype=torch.long, device=DEVICE)
            # -----------------------------------------------------------------

            loss = model.bpr_loss(users, pos_items, neg_items, lambda_reg=reg)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            progress.set_postfix(loss=f"{loss.item():.4f}")

        avg_loss = running_loss / n_batches
        print(f"🟢 Epoch {epoch:02d} | Avg-BPR-Loss: {avg_loss:.4f}")
    return model

def main():
    set_seed()
    print("Loading and preparing data...")
    edge_index, n_users, n_items, user_map, item_map  = load_data("assignment3/data/train.csv")
    edge_index_train, user_pos_train, user_pos_val = split_data(edge_index, n_users, n_items)
    trainable_users = np.array([u for u, pos in user_pos_train.items() if pos])

    print("Training LightGCN...")
    model = train_lightgcn(edge_index_train, n_users, n_items,
                       user_pos_train, trainable_users)

    print("Evaluating on validation set...")
    evaluate(model, user_pos_train, user_pos_val, n_users, n_items)

    torch.save(model.state_dict(), "lightgcn_model.pt")
    print("Model saved to lightgcn_model.pt")

if __name__ == "__main__":
    main()
