import os
os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"

import pandas as pd
import torch
from torch_geometric.data import Data
from torch_geometric.utils import degree
import faiss
import numpy as np
from collections import defaultdict

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EMB_DIM = 64
N_LAYERS = 3
MODEL_PATH = "assignment3/lightgcn/lightgcn_model2.pt"
TRAIN_PATH = "assignment3/data/train.csv"
TEST_PATH = "assignment3/data/test.csv"

# Load your trained LightGCN model (exact same definition as training)
class LightGCN(torch.nn.Module):
    def __init__(self, n_users, n_items, emb_dim, n_layers):
        super().__init__()
        self.user_embedding = torch.nn.Embedding(n_users, emb_dim)
        self.item_embedding = torch.nn.Embedding(n_items, emb_dim)
        self.n_layers = n_layers

    def forward(self, edge_index, edge_weight):
        x = torch.cat([self.user_embedding.weight, self.item_embedding.weight], dim=0)
        all_emb = [x]
        adj = torch.sparse_coo_tensor(edge_index, edge_weight, (x.size(0), x.size(0)))
        for _ in range(self.n_layers):
            x = torch.sparse.mm(adj, x)
            x = torch.nn.functional.normalize(x, dim=1)
            all_emb.append(x)
        final = torch.stack(all_emb, dim=1).mean(dim=1)
        return final[:self.user_embedding.num_embeddings], final[self.user_embedding.num_embeddings:]

# ===== Load mappings from train set ===== #
train_df = pd.read_csv(TRAIN_PATH)
user2idx = {u: i for i, u in enumerate(train_df["user_id"].unique())}
item2idx = {i: j for j, i in enumerate(train_df["item_id"].unique())}

n_users = len(user2idx)
n_items = len(item2idx)

train_df["uid"] = train_df["user_id"].map(user2idx)
train_df["iid"] = train_df["item_id"].map(item2idx)

# ===== Build full graph (from train_df only!) ===== #
edge_index = torch.LongTensor([
    np.concatenate([train_df["uid"], train_df["iid"] + n_users]),
    np.concatenate([train_df["iid"] + n_users, train_df["uid"]])
])

deg = degree(edge_index[0], num_nodes=n_users + n_items)
inv_sqrt = deg.pow(-0.5)
inv_sqrt[torch.isinf(inv_sqrt)] = 0
norm = inv_sqrt[edge_index[0]] * inv_sqrt[edge_index[1]]

data = Data(
    num_nodes=n_users + n_items,
    edge_index=edge_index,
    edge_weight=norm
).to(DEVICE)

# ===== Load trained model ===== #
model = LightGCN(n_users, n_items, EMB_DIM, N_LAYERS).to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()

# ===== Compute embeddings ===== #
with torch.no_grad():
    u_emb, i_emb = model(data.edge_index, data.edge_weight)

u_emb_np = u_emb.cpu().numpy()
i_emb_np = i_emb.cpu().numpy()

# ===== Build FAISS index ===== #
index = faiss.IndexFlatIP(EMB_DIM)
index.add(i_emb_np)

# ===== Load test data and map IDs ===== #
test_df = pd.read_csv(TEST_PATH)
test_df = test_df[
    test_df["user_id"].isin(user2idx) & test_df["item_id"].isin(item2idx)
].copy()

test_df["uid"] = test_df["user_id"].map(user2idx)
test_df["iid"] = test_df["item_id"].map(item2idx)

# ===== Ground truth dictionary ===== #
gt = test_df.groupby("uid")["iid"].apply(set).to_dict()

# ===== Training items for filtering ===== #
train_items = train_df.groupby("uid")["iid"].apply(set).to_dict()

# ===== Recall@10 evaluation ===== #
def recall_k(preds, truth, k=10):
    hits = 0
    total = 0
    for u in truth:
        pred_u = preds.get(u, [])
        hits += len(set(pred_u[:k]) & truth[u])
        total += len(truth[u])
    return hits / total if total > 0 else 0.0

# ===== Generate predictions ===== #
preds = {}
for uid in gt.keys():
    user_vector = u_emb_np[uid].reshape(1, -1).astype("float32")
    _, indices = index.search(user_vector, 20)  # get more for filtering

    seen = train_items.get(uid, set())
    recommended = [i for i in indices[0] if i not in seen][:10]  # filter training items

    preds[uid] = recommended

print("Debugging info:")
print(f"Number of test users after filtering: {len(gt)}")

# Print a sample user’s ground truth and predictions
sample_uid = next(iter(gt))
print(f"Sample user ID: {sample_uid}")
print("Ground truth items:", gt[sample_uid])

user_vector = u_emb_np[sample_uid].reshape(1, -1).astype("float32")
_, indices = index.search(user_vector, 20)
seen = train_items.get(sample_uid, set())
recommended = [i for i in indices[0] if i not in seen][:10]

print("Recommended items:", recommended)
print("Intersection with ground truth:", set(recommended) & gt[sample_uid])

# Reverse index
idx2item = {v: k for k, v in item2idx.items()}

print("Ground truth original item IDs:", [idx2item[iid] for iid in gt[sample_uid]])
print("Recommended original item IDs:", [idx2item[i] for i in recommended])
# ===== Compute Recall@10 ===== #
recall10 = recall_k(preds, gt, k=10)
print(f"Final Recall@10 on test set: {recall10:.4f}")
