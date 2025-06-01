import pandas as pd
import numpy as np
from sklearn.decomposition import TruncatedSVD
from scipy.sparse import csr_matrix
from sklearn.model_selection import train_test_split
import optuna
import joblib

TRAIN_PATH = "data/train.csv"
TEST_PATH = "data/test.csv"
# Load data
train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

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

# Optuna hyperparameter tuning on validation set
def objective(trial):
    n_components = trial.suggest_categorical("n_components", [32, 64, 128])    
    n_iter = trial.suggest_int("n_layers", 5, 20)
    n_oversamples = trial.suggest_int("n_layers", 5, 20)
    
    svd = TruncatedSVD(
        n_components=n_components,
        n_iter=n_iter,
        n_oversamples=n_oversamples,
        random_state=42
    )
    user_factors = svd.fit_transform(interaction_matrix)
    item_factors = svd.components_.T
    preds = recommend_top_k(user_factors, item_factors, list(val_ground_truth.keys()), train_items, k=10)
    rec = recall_k(preds, val_ground_truth, k=10)
    return rec

# Performing hyperparameter optimization
study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=40)

# Save study
joblib.dump(study, "optuna_study_svd.pkl")
print("Study saved to optuna_study_svd.pkl")
