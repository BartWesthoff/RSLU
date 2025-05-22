import os
import torch
import numpy as np
import random
import pandas as pd
from scipy.sparse import csr_matrix
from torch.utils.data import Dataset
from tqdm import tqdm
from collections import defaultdict
from src.model import LightGCN  
from assignment3.lightgcn.src.evaluate import evaluate

def set_seed(CONFIG):
    torch.manual_seed(CONFIG['SEED'])
    np.random.seed(CONFIG['SEED'])
    random.seed(CONFIG['SEED'])

# Split train/val by user
def split_data(CONFIG, edge_index, n_users, n_items):
    np.random.seed(CONFIG['SEED'])
    user_inter = defaultdict(list)
    # gather interactions per user
    for u, i in zip(edge_index[0], edge_index[1]):
        if u < n_users:
            user_inter[u].append(i - n_users)

    user_pos_train, user_pos_val = defaultdict(set), defaultdict(set)
    for u, items in user_inter.items():
        if len(items) == 1:
            user_pos_train[u].add(items[0])
            continue
        n_val = max(1, int(len(items) * CONFIG['VAL_RATIO']))
        val_items = set(np.random.choice(items, n_val, replace=False))
        train_items = set(items) - val_items
        user_pos_val[u] = val_items
        user_pos_train[u] = train_items

    # rebuild edge_index for training
    train_edges = [(u, i + n_users) for u, items in user_pos_train.items() for i in items]
    edge_index_train = np.array(train_edges).T
    return edge_index_train, user_pos_train, user_pos_val

# Train LightGCN
def train_lightgcn(CONFIG, edge_index, n_users, n_items, user_pos_train, trainable_users):
    model = LightGCN(n_users, n_items, CONFIG['EMBED_DIM'], CONFIG['N_LAYERS'],
                     edge_index=torch.tensor(edge_index).long()).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG['LR'])

    n_edges = edge_index.shape[1]
    steps_per_epoch = max(1, n_edges // CONFIG['BATCH_SIZE'])

    for epoch in range(1, CONFIG['EPOCHS']+1):
        model.train()
        total_loss = 0.0
        pbar = tqdm(range(steps_per_epoch), desc=f"Epoch {epoch}/{CONFIG['EPOCHS']}", ncols=80, leave=False)
        for _ in pbar:
            users = np.random.choice(trainable_users, size=CONFIG['BATCH_SIZE'])
            pos_items, neg_items = [], []
            for u in users:
                pos = random.choice(list(user_pos_train[u]))
                neg = random.randint(0, n_items-1)
                while neg in user_pos_train[u]:
                    neg = random.randint(0, n_items-1)
                pos_items.append(pos)
                neg_items.append(neg)

            users_t = torch.tensor(users, device=DEVICE)
            pos_t = torch.tensor(pos_items, device=DEVICE)
            neg_t = torch.tensor(neg_items, device=DEVICE)

            loss = model.bpr_loss(users_t, pos_t, neg_t, lambda_reg=CONFIG['REG'])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        avg_loss = total_loss / steps_per_epoch
        print(f"Epoch {epoch} | Avg BPR Loss: {avg_loss:.4f}")
    return model

if __name__ == "__main__":    
    print("torch:", torch.__version__)
    print("cuda available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("device name:", torch.cuda.get_device_name(0))
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {DEVICE}")

    # Configurations
    CONFIG = {
        'TRAIN_PATH': 'assignment3/data/train.csv',
        'MODEL_PATH': 'assignment3/lightgcn/lightgcn_model2.pt',
        'EMBED_DIM': 64,
        'N_LAYERS': 3,
        'LR': 1e-3,
        'REG': 1e-4,
        'BATCH_SIZE': 4096,
        'EPOCHS': 10,
        'VAL_RATIO': 0.1,
        'SEED': 42,
    }

    set_seed(CONFIG)

    # Load & map data
    TRAIN_PATH = CONFIG['TRAIN_PATH']
    df = pd.read_csv(TRAIN_PATH)

    # Create mappings
    user2idx = {uid: idx for idx, uid in enumerate(df['user_id'].unique())}
    item2idx = {iid: idx for idx, iid in enumerate(df['item_id'].unique())}
    idx2user = {idx: uid for uid, idx in user2idx.items()}
    idx2item = {idx: iid for iid, idx in item2idx.items()}

    # Map ids
    df['uid'] = df['user_id'].map(user2idx)
    df['iid'] = df['item_id'].map(item2idx)

    # Counts
    n_users = len(user2idx)
    n_items = len(item2idx)
    print(f"#users={n_users}, #items={n_items}, #interactions={len(df)}")

    # Build full edge_index for splitting
    u = df['uid'].to_numpy()
    v = df['iid'].to_numpy() + n_users
    edge_index = np.vstack([np.concatenate([u, v]), np.concatenate([v, u])])

    edge_index_train, user_pos_train, user_pos_val = split_data(CONFIG, edge_index, n_users, n_items)
    trainable_users = np.array([u for u, items in user_pos_train.items() if items])

    model = train_lightgcn(CONFIG, edge_index_train, n_users, n_items, user_pos_train, trainable_users)

    # Evaluate
    print("Evaluating...")
    evaluate(model, user_pos_train, user_pos_val, n_users, n_items)

    # Save model
    os.makedirs("assignment3/lightgcn", exist_ok=True)
    torch.save(model.state_dict(), CONFIG['MODEL_PATH'])
    print("Model saved.")