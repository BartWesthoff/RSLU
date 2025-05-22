import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import pandas as pd
import numpy as np
import torch
import faiss
from src.model import LightGCN
from torch_geometric.data import Data
from torch_geometric.utils import degree
from collections import defaultdict

# Configuration 
TRAIN_PATH = "assignment3/data/train.csv"
TEST_PATH  = "assignment3/data/test.csv"
MODEL_PATH = "assignment3/lightgcn/lightgcn_model_final.pt"
EMB_DIM    = 64
N_LAYERS   = 4
K          = 10  # top-K recommendations

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load & map TRAIN data 
df_train = pd.read_csv(TRAIN_PATH)
user2idx = {uid: i for i, uid in enumerate(df_train["user_id"].unique())}
item2idx = {iid: j for j, iid in enumerate(df_train["item_id"].unique())}
n_users, n_items = len(user2idx), len(item2idx)

train_df = df_train.copy()
train_df["uid"] = train_df["user_id"].map(user2idx)
train_df["iid"] = train_df["item_id"].map(item2idx)

# Build bidirectional edge_index as a LongTensor
u = train_df["uid"].to_numpy()
v = train_df["iid"].to_numpy() + n_users
edge_index = np.vstack([np.concatenate([u, v]),
                        np.concatenate([v, u])])
edge_index_tensor = torch.tensor(edge_index, dtype=torch.long)

# Normalize edge weights
deg = degree(edge_index_tensor[0], num_nodes=n_users + n_items)
inv_sqrt = deg.pow(-0.5)
inv_sqrt[torch.isinf(inv_sqrt)] = 0
edge_weight = inv_sqrt[edge_index_tensor[0]] * inv_sqrt[edge_index_tensor[1]]

# Pack into Data and move to device
data = Data(
    num_nodes=n_users + n_items,
    edge_index=edge_index_tensor,
    edge_weight=edge_weight
).to(device)

# Load the trained model 
model = LightGCN(n_users, n_items, EMB_DIM, N_LAYERS).to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

# Compute user/item embeddings 
with torch.no_grad():
    u_emb, i_emb = model(data.edge_index, data.edge_weight)
    u_emb_np = u_emb.cpu().numpy().astype("float32")
    i_emb_np = i_emb.cpu().numpy().astype("float32")

# Build FAISS index over item embeddings
faiss.omp_set_num_threads(os.cpu_count() or 1)
faiss_index = faiss.IndexFlatL2(EMB_DIM)
faiss_index.add(i_emb_np)

# Load & prepare TEST set 
df_test = pd.read_csv(TEST_PATH)
# Keep only users/items seen in training
df_test = df_test[
    df_test["user_id"].isin(user2idx) &
    df_test["item_id"].isin(item2idx)
].copy()
df_test["uid"] = df_test["user_id"].map(user2idx)
df_test["iid"] = df_test["item_id"].map(item2idx)

# Create ground-truth and seen-items dicts
gt = df_test.groupby("uid")["iid"].apply(set).to_dict()
train_seen = train_df.groupby("uid")["iid"].apply(set).to_dict()

# Generate top-K recs, filtering out train-seen items 
preds = {}
for uid, true_items in gt.items():
    seen = train_seen.get(uid, set())
    # we need K unseen recommendations, so request K + len(seen)
    needed = K + len(seen)
    user_vec = u_emb_np[uid:uid+1]            # (1 × D)
    _, idxs = faiss_index.search(user_vec, needed)  # (1 × needed)
    # filter out any seen items, take top K
    recs = [i for i in idxs[0] if i not in seen][:K]
    preds[uid] = recs

# Compute Recall@K 
hits = 0
total = 0
for uid, true_items in gt.items():
    recs = preds.get(uid, [])
    hits += len(set(recs) & true_items)
    total += len(true_items)
recall_at_k = hits / total if total > 0 else 0.0

print(f"Final Recall@{K}: {recall_at_k:.4f}")
