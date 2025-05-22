import pandas as pd
import numpy as np
import random
import torch
from collections import defaultdict

def load_data(path="data/train.csv"):
    # Load mappings from train set
    df = pd.read_csv(path)
    assert "user_id" in df.columns and "item_id" in df.columns

    user2idx = {u: i for i, u in enumerate(df["user_id"].unique())}
    item2idx = {i: j for j, i in enumerate(df["item_id"].unique())}

    n_users = len(user2idx)
    n_items = len(item2idx)

    df["uid"] = df["user_id"].map(user2idx)
    df["iid"] = df["item_id"].map(item2idx)

    # Build full graph 
    edge_index = torch.LongTensor([
        np.concatenate([df["uid"], df["iid"] + n_users]),
        np.concatenate([df["iid"] + n_users, df["uid"]])
    ])

    return df, edge_index, n_users, n_items, user2idx, item2idx


def split_data(CONFIG, edge_index, n_users, n_items, val_ratio=0.1):
    if isinstance(edge_index, torch.Tensor):
        edge_index = edge_index.cpu().numpy()

    user_interactions = defaultdict(list)
    # only collect u < n_users, and only when the neighbor is an item
    for u, v in zip(edge_index[0], edge_index[1]):
        u, v = int(u), int(v)
        if u < n_users and v >= n_users:
            user_interactions[u].append(v - n_users)

    user_pos_train = defaultdict(set)
    user_pos_val = defaultdict(set)

    for u, items in user_interactions.items():
        if len(items) == 1:
            user_pos_train[u].add(items[0])
            continue

        n_val = max(1, int(len(items) * val_ratio))
        val_items = set(random.sample(items, n_val))
        train_items = set(items) - val_items

        user_pos_train[u].update(train_items)
        user_pos_val[u].update(val_items)

    train_edges = [(u, i + n_users) for u, train_items in user_pos_train.items() for i in train_items]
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
