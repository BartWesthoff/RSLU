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
MODEL_PATH = "assignment3/lightgcn/lightgcn_model2.pt"
EMB_DIM    = 128
N_LAYERS   = 3
K          = 100  # top-K recommendations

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
import pickle
with open("assignment3/lightgcn/user2idx.pkl", "rb") as f:
    user2idx = pickle.load(f)
with open("assignment3/lightgcn/item2idx.pkl", "rb") as f:
    item2idx = pickle.load(f)
df_test["uid"] = df_test["user_id"].map(user2idx)
df_test["iid"] = df_test["item_id"].map(item2idx)

# Create ground-truth and seen-items dicts
gt = df_test.groupby("uid")["iid"].apply(set).to_dict()
train_seen = train_df.groupby("uid")["iid"].apply(set).to_dict()

print("Number of test users:", len(gt))
print("Test users example:", list(gt.keys())[:5])
for uid, items in list(gt.items())[:5]:
    print("User", uid, "test items:", items)
    print("User", uid, "train seen:", train_seen.get(uid, set()))
    print("User", uid, "test unseen:", items - train_seen.get(uid, set()))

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

for uid, recs in list(preds.items())[:5]:
    print("User", uid, "recommended items:", recs)

# for uid in gt:
#     seen = train_seen.get(uid, set())
#     num_unseen = n_items - len(seen)
#     print(f"User {uid} can be recommended {num_unseen} items (not seen in train)")

# Compute Recall@K 
hits = 0
total = 0
for uid, true_items in gt.items():
    recs = preds.get(uid, [])
    hits += len(set(recs) & true_items)
    total += len(true_items)
recall_at_k = hits / total if total > 0 else 0.0

print(f"Final Recall@{K}: {recall_at_k:.4f}")

# Print out test item ID, embedding index, and recommended indices/IDs for user 120
test_user = 120
test_item_ids = df_test[df_test["uid"] == test_user]["item_id"].tolist()
test_item_iids = df_test[df_test["uid"] == test_user]["iid"].tolist()

first_10 = list(item2idx.items())[:10]
print("First 10 of item2idx:", first_10)

print("User", test_user, "test item_id:", test_item_ids)
print("User", test_user, "test item iid (embedding index):", test_item_iids)
print("User", test_user, "recommended item indices:", preds[test_user])
# Now also print the *item_id* for each recommended embedding index:
inv_item2idx = {v: k for k, v in item2idx.items()}
rec_item_ids = [inv_item2idx[i] for i in preds[test_user]]
print("User", test_user, "recommended item_ids:", rec_item_ids)

print("Does the recommended list include the test iid?", test_item_iids[0] in preds[test_user])
print("Does the recommended list include the test item id?", test_item_ids[0] in rec_item_ids)

import random
random_preds = {}
for uid in gt:
    # Generate K random item indices per user (make sure not to recommend items not in embedding range)
    # If you want to exclude train_seen items like your model, use:
    seen = train_seen.get(uid, set())
    pool = [i for i in range(n_items) if i not in seen]
    if len(pool) < K:
        pool = list(range(n_items))  # fallback to all items
    random_preds[uid] = random.sample(pool, K)

# Now compute Recall@K for random
hits = 0
total = 0
for uid, true_items in gt.items():
    recs = random_preds.get(uid, [])
    hits += len(set(recs) & true_items)
    total += len(true_items)
random_recall = hits / total if total > 0 else 0.0

print(f"Random Recall@{K}: {random_recall:.4f}")