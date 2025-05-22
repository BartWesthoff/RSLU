import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import pandas as pd
import numpy as np
import torch
import faiss
from src.model import LightGCN

# Paths and constants
TRAIN_PATH = "assignment3/data/train.csv"
TEST_PATH = "assignment3/data/test.csv"
MODEL_PATH = "assignment3/lightgcn/lightgcn_model2.pt"
EMB_DIM = 64
N_LAYERS = 3
K = 10  # number of recommendations

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load and map train data
df_train = pd.read_csv(TRAIN_PATH)
# Create mappings
user2idx = {uid: idx for idx, uid in enumerate(df_train['user_id'].unique())}
item2idx = {iid: idx for idx, iid in enumerate(df_train['item_id'].unique())}
idx2user = {idx: uid for uid, idx in user2idx.items()}
idx2item = {idx: iid for iid, idx in item2idx.items()}
# Map to internal indices
train_df = df_train.copy()
train_df['uid'] = train_df['user_id'].map(user2idx)
train_df['iid'] = train_df['item_id'].map(item2idx)
# Number of users/items
n_users = len(user2idx)
n_items = len(item2idx)

# Build sparse adjacency for LightGCN
# Bipartite edges (users 0..n_users-1, items offset by n_users)
u = train_df['uid'].to_numpy()
v = train_df['iid'].to_numpy() + n_users
# Build edge_index bi-directional
edge_index = np.vstack([np.concatenate([u, v]), np.concatenate([v, u])])
edge_index_tensor = torch.tensor(edge_index, dtype=torch.long)

# Instantiate and load weights
model = LightGCN(n_users, n_items, EMB_DIM, N_LAYERS, edge_index_tensor).to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

# Compute embeddings
with torch.no_grad():
    u_emb, i_emb = model()
# Convert to numpy
u_emb_np = u_emb.cpu().numpy().astype('float32')
i_emb_np = i_emb.cpu().numpy().astype('float32')

# Build FAISS index
NUM_THREADS = os.cpu_count() or 1
faiss.omp_set_num_threads(NUM_THREADS)
index = faiss.IndexFlatL2(EMB_DIM)
index.add(i_emb_np)

# Prepare test data and ground truth
test_df = pd.read_csv(TEST_PATH)
test_df = test_df[
    test_df['user_id'].isin(user2idx) & test_df['item_id'].isin(item2idx)
].copy()
test_df['uid'] = test_df['user_id'].map(user2idx)
test_df['iid'] = test_df['item_id'].map(item2idx)
# Ground truth dict
gt = test_df.groupby('uid')['iid'].apply(set).to_dict()
# Training items for filtering
train_items = train_df.groupby('uid')['iid'].apply(set).to_dict()

# Recall@K evaluation
def recall_k(preds, truth, k=K):
    hits, total = 0, 0
    for u, true_set in truth.items():
        pred_list = preds.get(u, [])[:k]
        hits += len(set(pred_list) & true_set)
        total += len(true_set)
    return hits / total if total > 0 else 0.0

# Generate predictions
preds = {}
for uid, true_set in gt.items():
    seen = train_items.get(uid, set())
    needed = K + len(seen)
    user_vec = u_emb_np[uid:uid+1]
    _, indices = index.search(user_vec, needed)
    recs = [i for i in indices[0] if i not in seen][:K]
    preds[uid] = recs

# Compute and print Recall
recall10 = recall_k(preds, gt)
print(f"Final Recall@{K}: {recall10:.4f}")
