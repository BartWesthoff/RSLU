import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import random
import torch
torch.cuda.empty_cache()
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
from torch_geometric.data import Data
from torch_geometric.utils import degree
from collections import defaultdict
from tqdm import tqdm

# ========= Configuration ========= #
TRAIN_PATH       = "data/train.csv"
TEST_PATH        = "data/test.csv"
MODEL_PATH       = "lightgcn/lightgcn_model.pt"
ITEM_META_PATH   = "data/item_meta.csv"
SAMPLE_SUB_PATH  = "data/sample_submission.csv"
EMB_DIM          = 128
N_LAYERS         = 4
BATCH_SIZE       = 2048
EPOCHS           = 100
LR               = 0.0013468677719084914
ALPHA            = 0.9998311031954159
WEIGHT_DECAY     = 7.561716558595193e-06
DEVICE           = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ========= Preprocessing ========= #
def prepare_item_features(item2idx, meta_path=ITEM_META_PATH):
    meta = pd.read_csv(meta_path)
    meta = meta[meta["item_id"].isin(item2idx.keys())].copy()
    meta["iid"] = meta["item_id"].map(item2idx)
    meta = meta.dropna(subset=["iid"])
    meta["iid"] = meta["iid"].astype(int)
    meta = meta.set_index("iid").reindex(range(len(item2idx))).reset_index()

    meta["main_category"] = meta["main_category"].fillna("UNKNOWN")
    meta["store"] = meta["store"].fillna("UNKNOWN")
    meta["categories"] = meta["categories"].fillna("UNKNOWN")
    meta["parent_asin"] = meta["parent_asin"].fillna("UNKNOWN")
    meta["price"] = meta["price"].fillna(0)
    meta["average_rating"] = meta["average_rating"].fillna(0)
    meta["rating_number"] = meta["rating_number"].fillna(0)

    meta["cat_idx"], cat2idx = pd.factorize(meta["main_category"])
    meta["store_idx"], store2idx = pd.factorize(meta["store"])
    meta["categories_idx"], categories2idx = pd.factorize(meta["categories"])
    meta["parent_idx"], parent2idx = pd.factorize(meta["parent_asin"])

    numeric_features = np.stack([
        meta["price"].astype(float).to_numpy(),
        meta["average_rating"].astype(float).to_numpy(),
        meta["rating_number"].astype(float).to_numpy()
    ], axis=1)

    cat_idx = meta["cat_idx"].to_numpy()
    store_idx = meta["store_idx"].to_numpy()
    categories_idx = meta["categories_idx"].to_numpy()
    parent_idx = meta["parent_idx"].to_numpy()

    assert cat_idx.max() < len(cat2idx)
    assert store_idx.max() < len(store2idx)
    assert categories_idx.max() < len(categories2idx)
    assert parent_idx.max() < len(parent2idx)

    return (
        numeric_features,
        cat_idx,
        store_idx,
        categories_idx,
        parent_idx,
        len(cat2idx),
        len(store2idx),
        len(categories2idx),
        len(parent2idx),
        numeric_features.shape[1]
    )


def load_data(path=TRAIN_PATH):
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")
    df = pd.concat([train, test], ignore_index=True)
    df = df.sort_values("timestamp").reset_index(drop=True)

    user_map = {u: i for i, u in enumerate(df["user_id"].unique())}
    item_map = {i: j for j, i in enumerate(df["item_id"].unique())}
    df["uid"] = df["user_id"].map(user_map)
    df["iid"] = df["item_id"].map(item_map)

    n_users = len(user_map)
    n_items = len(item_map)

    user_nodes = df["uid"].to_numpy()
    item_nodes = df["iid"].to_numpy()

    edge_index = torch.LongTensor([
        np.concatenate([user_nodes, item_nodes + n_users]),
        np.concatenate([item_nodes + n_users, user_nodes])
    ])

    user_pos_dict = defaultdict(set)
    for u, i in zip(user_nodes, item_nodes):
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
class HybridLightGCN(nn.Module):
    def __init__(self, n_users, n_items, emb_dim, n_layers,
                 n_cat, n_store, n_categories, n_parent, feature_dim, numeric_features, alpha=0.5):
        super().__init__()
        self.user_embedding = nn.Embedding(n_users, emb_dim)
        self.item_embedding = nn.Embedding(n_items, emb_dim)
        self.cat_embedding = nn.Embedding(n_cat, emb_dim)
        self.store_embedding = nn.Embedding(n_store, emb_dim)
        self.categories_embedding = nn.Embedding(n_categories, emb_dim)
        self.parent_embedding = nn.Embedding(n_parent, emb_dim)
        self.feat_linear = nn.Linear(feature_dim, emb_dim)
        self.n_layers = n_layers
        self.alpha = alpha
        self.register_buffer('numeric_features', torch.tensor(numeric_features, dtype=torch.float))

    def forward(self, edge_index, edge_weight, cat_idx, store_idx, categories_idx, parent_idx):
        x = torch.cat([self.user_embedding.weight, self.item_embedding.weight], dim=0)
        all_emb = [x]
        adj = torch.sparse_coo_tensor(edge_index, edge_weight,
                                      (x.size(0), x.size(0)), device=x.device)
        for _ in range(self.n_layers):
            x = torch.sparse.mm(adj, x)
            all_emb.append(x)
        final = torch.stack(all_emb, dim=1).mean(dim=1)
        user_emb, item_emb = final[:self.user_embedding.num_embeddings], final[self.user_embedding.num_embeddings:]

        # Feature embeddings
        cat_emb = self.cat_embedding(cat_idx)
        store_emb = self.store_embedding(store_idx)
        categories_emb = self.categories_embedding(categories_idx)
        parent_emb = self.parent_embedding(parent_idx)
        num_emb = self.feat_linear(self.numeric_features.to(item_emb.device))
        item_feat_emb = cat_emb + store_emb + categories_emb + parent_emb + num_emb

        combined_item_emb = self.alpha * item_emb + (1 - self.alpha) * item_feat_emb
        return user_emb, combined_item_emb


# ========= Evaluate ========= #
def build_test_gt(test_path, user2idx, item2idx):
    test = pd.read_csv(test_path)
    test = test[test["user_id"].isin(user2idx) & test["item_id"].isin(item2idx)].copy()
    test["uid"] = test["user_id"].map(user2idx)
    test["iid"] = test["item_id"].map(item2idx)
    gt = test.groupby("uid")["iid"].apply(set).to_dict()
    return gt


def build_train_seen(df_train, user2idx, item2idx):
    df_train["uid"] = df_train["user_id"].map(user2idx)
    df_train["iid"] = df_train["item_id"].map(item2idx)
    seen = df_train.groupby("uid")["iid"].apply(set).to_dict()
    return seen


def recall_at_k(u_emb, i_emb, gt_dict, train_seen_dict, K=10, device="cpu", batch_size=256):
    uids = list(gt_dict.keys())
    recalls = []

    with torch.no_grad():
        for batch_start in range(0, len(uids), batch_size):
            batch_uids = uids[batch_start:batch_start + batch_size]
            user_vecs = u_emb[batch_uids]             # (B, D)
            scores = torch.matmul(user_vecs, i_emb.T) # (B, n_items)

            for row, uid in enumerate(batch_uids):
                seen = train_seen_dict.get(uid, set())
                if seen:
                    scores[row, list(seen)] = -float("inf")

            topk = torch.topk(scores, K, dim=1).indices.cpu().numpy()  # (B, K)

            for idx, uid in enumerate(batch_uids):
                pred_items = set(topk[idx])
                true_items = gt_dict[uid]
                if len(true_items) > 0:
                    hit = len(pred_items & true_items)
                    recall = hit / len(true_items)
                    recalls.append(recall)
    return float(np.mean(recalls)) if recalls else 0.0


# ========= Training ========= #
def bpr_loss(u_emb, pos_emb, neg_emb):
    pos_score = (u_emb * pos_emb).sum(dim=1)
    neg_score = (u_emb * neg_emb).sum(dim=1)
    return -F.logsigmoid(pos_score - neg_score).mean()


def train(user2idx, item2idx, test_gt, train_seen):
    edge_index, n_users, n_items, user_pos_train, _, _ = load_data()

    numeric_features, cat_idx, store_idx, categories_idx, parent_idx, \
        n_cat, n_store, n_categories, n_parent, feature_dim = prepare_item_features(item2idx)

    cat_idx_torch = torch.tensor(cat_idx, dtype=torch.long, device=DEVICE)
    store_idx_torch = torch.tensor(store_idx, dtype=torch.long, device=DEVICE)
    categories_idx_torch = torch.tensor(categories_idx, dtype=torch.long, device=DEVICE)
    parent_idx_torch = torch.tensor(parent_idx, dtype=torch.long, device=DEVICE)

    deg = degree(edge_index[0], num_nodes=n_users + n_items)
    inv_sqrt = deg.pow(-0.5)
    inv_sqrt[torch.isinf(inv_sqrt)] = 0
    norm = inv_sqrt[edge_index[0]] * inv_sqrt[edge_index[1]]

    data = Data(
        num_nodes=n_users + n_items,
        edge_index=edge_index,
        edge_weight=norm
    ).to(DEVICE)

    model = HybridLightGCN(
        n_users, n_items, EMB_DIM, N_LAYERS,
        n_cat, n_store, n_categories, n_parent, feature_dim, numeric_features, alpha=ALPHA
    ).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        users, pos, neg = sample_batch(user_pos_train, n_users, n_items, BATCH_SIZE)
        u_emb, i_emb = model(
            data.edge_index, data.edge_weight,
            cat_idx_torch, store_idx_torch, categories_idx_torch, parent_idx_torch
        )
        u_vec = u_emb[torch.LongTensor(users).to(DEVICE)]
        p_vec = i_emb[torch.LongTensor(pos).to(DEVICE)]
        n_vec = i_emb[torch.LongTensor(neg).to(DEVICE)]

        optimizer.zero_grad()
        loss = bpr_loss(u_vec, p_vec, n_vec)
        loss.backward()
        optimizer.step()

        print("Epoch", epoch, f"Loss: {loss.item():.4f}")

        model.eval()
        with torch.no_grad():
            u_emb_eval, i_emb_eval = model(
                data.edge_index, data.edge_weight,
                cat_idx_torch, store_idx_torch, categories_idx_torch, parent_idx_torch
            )
            recall = recall_at_k(u_emb_eval, i_emb_eval, test_gt, train_seen, K=10, device=DEVICE, batch_size=256)
            print(f"Recall@10 on test set: {recall:.4f}")

    torch.save(model.state_dict(), MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")
    return model, data, cat_idx_torch, store_idx_torch, categories_idx_torch, parent_idx_torch


if __name__ == "__main__":
    # Build mappings from combined (train+test) so indices align
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)
    all_df = pd.concat([train_df, test_df], ignore_index=True)
    user2idx = {u: i for i, u in enumerate(all_df["user_id"].unique())}
    item2idx = {i: j for j, i in enumerate(all_df["item_id"].unique())}

    # Build ground-truth for test and seen items for train
    test_gt = build_test_gt(TEST_PATH, user2idx, item2idx)
    train_seen = build_train_seen(train_df, user2idx, item2idx)

    # Train the model (returns trained model and tensors needed for embedding extraction)
    model, data, cat_idx_torch, store_idx_torch, categories_idx_torch, parent_idx_torch = train(
        user2idx, item2idx, test_gt, train_seen
    )

    # ========= Create Submission File ========= #
    # Load sample_submission.csv
    sample_submission = pd.read_csv(SAMPLE_SUB_PATH)
    submission_user_ids = sample_submission["user_id"].unique()

    # Filter to users seen during training
    known_submission_user_ids = [uid for uid in submission_user_ids if uid in user2idx]

    # Get final embeddings (user_emb, item_emb)
    model.eval()
    with torch.no_grad():
        u_emb_final, i_emb_final = model(
            data.edge_index, data.edge_weight,
            cat_idx_torch, store_idx_torch, categories_idx_torch, parent_idx_torch
        )

    # Invert the mappings for raw ID lookup
    idx2user = {v: k for k, v in user2idx.items()}
    idx2item = {v: k for k, v in item2idx.items()}

    # Generate top-10 recommendations for each known submission user
    top_k_recs = {}
    all_item_indices = torch.arange(len(item2idx)).to(DEVICE)
    K = 10

    for raw_uid in tqdm(known_submission_user_ids, desc="Generating recommendations"):
        uid = user2idx[raw_uid]
        user_vec = u_emb_final[uid].unsqueeze(0)                # (1, emb_dim)
        scores = torch.matmul(user_vec, i_emb_final.T).squeeze(0)  # (n_items,)

        # Mask out items the user has already seen in train
        seen = train_seen.get(uid, set())
        if seen:
            scores[list(seen)] = -float("inf")

        topk_indices = torch.topk(scores, K).indices.cpu().numpy()  # (K,)
        topk_raw_items = [idx2item[i] for i in topk_indices]
        top_k_recs[raw_uid] = topk_raw_items

    # Format predictions & save
    def format_predictions(pred_dict):
        rows = []
        for user_id, item_list in pred_dict.items():
            item_str = ",".join(map(str, item_list))
            rows.append({
                "ID": user_id,
                "user_id": user_id,
                "item_id": item_str
            })
        return pd.DataFrame(rows)

    submission_df = format_predictions(top_k_recs)
    submission_df.to_csv("submission_lightgcn.csv", index=False)
    print("Final submission saved: submission_lightgcn.csv")
