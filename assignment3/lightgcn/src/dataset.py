import pandas as pd
import numpy as np
import random
from collections import defaultdict

def load_data(path="data/train.csv"):
    df = pd.read_csv(path)
    assert "user_id" in df.columns and "item_id" in df.columns

    user_map = {u: i for i, u in enumerate(df["user_id"].unique())}
    item_map = {i: j for j, i in enumerate(df["item_id"].unique())}
    df["uid"] = df["user_id"].map(user_map)
    df["iid"] = df["item_id"].map(item_map)

    n_users = len(user_map)
    n_items = len(item_map)

    user_nodes = df["uid"].to_numpy()
    item_nodes = df["iid"].to_numpy() + n_users
    edge_index = np.stack([user_nodes, item_nodes], axis=0)

    # For sampling
    global user_pos_dict
    user_pos_dict = defaultdict(set)
    for u, i in zip(user_nodes, item_nodes):
        user_pos_dict[u].add(i)

    return edge_index, n_users, n_items, user_map, item_map


def split_data(
    edge_index: np.ndarray,
    n_users: int,
    n_items: int,
    val_ratio: float = 0.10,
):
    """
    Split each user’s interactions into train/val.

    Returns
    -------
    edge_index_train : np.ndarray(2, E_train)
        Only the training edges.
    user_pos_train   : dict[int, set[int]]
        Positives per user (0-based item ids) for training.
    user_pos_val     : dict[int, set[int]]
        Positives per user for validation.
    """
    user_interactions: dict[int, list[int]] = defaultdict(list)
    for u, i in zip(edge_index[0], edge_index[1]):
        user_interactions[int(u)].append(int(i) - n_users)  # shift to [0, n_items)

    user_pos_train: dict[int, set[int]] = defaultdict(set)
    user_pos_val: dict[int, set[int]] = defaultdict(set)

    for u, items in user_interactions.items():
        if len(items) == 1:                              # keep singleton in train
            user_pos_train[u].update(items)
            continue

        n_val = max(1, int(len(items) * val_ratio))      # guarantee ≥1 val if possible
        val_items = set(random.sample(items, n_val))
        train_items = set(items) - val_items

        user_pos_train[u].update(train_items)
        user_pos_val[u].update(val_items)

    # Build edge_index for training only (shift items back by +n_users)
    train_edges = [(u, i + n_users) for u, items in user_pos_train.items() for i in items]
    edge_index_train = np.array(train_edges, dtype=np.int64).T  # shape (2, E_train)

    return edge_index_train, user_pos_train, user_pos_val


def sample_batch(edge_index, n_users, n_items, batch_size):
    """
    Uniformly samples (user, pos_item, neg_item) triplets
    """
    users = np.random.randint(0, n_users, size=batch_size)
    pos_items = []
    neg_items = []

    for u in users:
        pos = random.choice(list(user_pos_dict[u]))
        while True:
            neg = random.randint(n_users, n_users + n_items - 1)
            if neg not in user_pos_dict[u]:
                break
        pos_items.append(pos)
        neg_items.append(neg)

    return users, pos_items, neg_items
