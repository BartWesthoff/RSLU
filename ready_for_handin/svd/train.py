import pandas as pd
import numpy as np
from sklearn.decomposition import TruncatedSVD
from scipy.sparse import csr_matrix
from sklearn.model_selection import train_test_split

TRAIN_PATH = "data/train.csv"
TEST_PATH = "data/test.csv"

# Load data
train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)
sample_submission_df = pd.read_csv('data/sample_submission.csv')

# Create id mappings
user2idx = {u: i for i, u in enumerate(train_df["user_id"].unique())}
item2idx = {i: j for j, i in enumerate(train_df["item_id"].unique())}
idx2user = {i: u for u, i in user2idx.items()}
idx2item = {j: i for i, j in item2idx.items()}

train_df["user"] = train_df["user_id"].map(user2idx)
train_df["item"] = train_df["item_id"].map(item2idx)

num_users = len(user2idx)
num_items = len(item2idx)

# Split data into training and validation
train_df, val_df = train_test_split(train_df, test_size=0.1, random_state=42)

# Build train matrix
interaction_matrix = csr_matrix(
    (np.ones(len(train_df)), (train_df['user'], train_df['item'])),
    shape=(num_users, num_items)
)

# Train items and validation ground truth
train_items = train_df.groupby("user")["item"].apply(set).to_dict()

# Validation ground truth
val_df = val_df[val_df["user_id"].isin(user2idx) & val_df["item_id"].isin(item2idx)].copy()
val_df["uid"] = val_df["user_id"].map(user2idx)
val_df["iid"] = val_df["item_id"].map(item2idx)
val_ground_truth = val_df.groupby("uid")["iid"].apply(set).to_dict()

# Calculate recall@k
def recall_k(preds, truth, k=10):
    hits = 0
    total = 0
    for u_idx in truth:
        pred_u = preds.get(u_idx, [])
        hits += len(set(pred_u[:k]) & truth[u_idx])
        total += len(truth[u_idx])
    return hits / total if total > 0 else 0.0

# Recommend top k
def recommend_top_k(user_factors, item_factors, user_indices, train_items_dict, k=10):
    preds = {}
    for uid in user_indices:
        scores = user_factors[uid] @ item_factors.T
        top_items = np.argpartition(scores, -k*2)[-k*2:]
        top_items = top_items[np.argsort(scores[top_items])[::-1]]
        seen = train_items_dict.get(uid, set())
        filtered = [item_idx for item_idx in top_items if item_idx not in seen][:k]
        preds[uid] = filtered if filtered else list(idx2item.keys())[:k]
    return preds

# Combine the train and validation data for the final model
full_train_df = pd.concat([
    train_df[['user', 'item']],
    val_df[['uid', 'iid']].rename(columns={'uid': 'user', 'iid': 'item'})
], ignore_index=True)

full_train_items = full_train_df.groupby("user")["item"].apply(set).to_dict()

# Create full interaction matrix
full_interaction_matrix = csr_matrix(
    (np.ones(len(full_train_df)), (full_train_df['user'], full_train_df['item'])),
    shape=(num_users, num_items)
)

# Train final SVD model with best hyperparameters
best_n_components = 64
best_n_iter = 15

svd = TruncatedSVD(n_components=best_n_components, n_iter=best_n_iter, random_state=42)
user_factors = svd.fit_transform(full_interaction_matrix)
item_factors = svd.components_.T

# Submission users
submission_user_ids = sample_submission_df["user_id"].unique()
known_submission_user_ids = [uid for uid in submission_user_ids if uid in user2idx]
known_submission_user_indices = [user2idx[uid] for uid in known_submission_user_ids]

# Make the recommendation for the submission users
top_k_recs = recommend_top_k(user_factors, item_factors, known_submission_user_indices, full_train_items, k=10)

# Map back to original user/item IDs
idx2user = {v: k for k, v in user2idx.items()}
idx2item = {v: k for k, v in item2idx.items()}

sample_preds_ids = {
    idx2user[u]: [idx2item[i] for i in items] for u, items in top_k_recs.items()
}

# Format predictions
def format_predictions(pred_dict):
    rows = []
    for user_id, item_ids in pred_dict.items():
        item_str = ",".join(map(str, item_ids))
        rows.append({
            "ID": user_id,
            "user_id": user_id,
            "item_id": item_str
        })
    return pd.DataFrame(rows)

submission_df = format_predictions(sample_preds_ids)
submission_df.to_csv('submission_final_svd.csv', index=False)

print("Final submission saved: submission_final_svd.csv")