import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# --- Load Data ---
meta_data = pd.read_csv('data/item_meta.csv').drop(
    columns=['images', 'main_category', 'bought_together', 'videos', 'categories']
)
meta_data['description'] = meta_data['description'].fillna('')
meta_data['features']    = meta_data['features'].fillna('')
meta_data['title']       = meta_data['title'].fillna('')
meta_data['content']     = (
    meta_data['title'] 
    + ' ' + meta_data['description'] 
    + ' ' + meta_data['features']
)

sample_submission = pd.read_csv('data/sample_submission.csv')
df               = pd.read_csv('data/train.csv')  # Main interaction data
test             = pd.read_csv('data/test.csv')   # For leaderboard (not used in splitting)

# --- Temporal Train/Val Split ---
df = df.sort_values(['user_id', 'timestamp'])

train_rows, val_rows = [], []

for user_id, user_df in df.groupby('user_id'):
    user_df = user_df.sort_values('timestamp')
    n = len(user_df)
    if n < 2:
        train_rows.append(user_df)
        continue
    split = int(np.floor(0.9 * n))
    train_rows.append(user_df.iloc[:split])
    val_rows.append(user_df.iloc[split:])

train_df = pd.concat(train_rows, axis=0).reset_index(drop=True)
val_df   = pd.concat(val_rows, axis=0).reset_index(drop=True)

print("Train shape:", train_df.shape)
print("Validation shape:", val_df.shape)

# --- Remap User/Item Indices using only training data ---
sorted_item_ids = sorted(train_df['item_id'].unique())
sorted_user_ids = sorted(train_df['user_id'].unique())

user2idx = {uid: idx for idx, uid in enumerate(sorted_user_ids)}
item2idx = {iid: idx for idx, iid in enumerate(sorted_item_ids)}

idx2user = {idx: uid for uid, idx in user2idx.items()}
idx2item = {idx: iid for iid, idx in item2idx.items()}

train_df['user'] = train_df['user_id'].map(user2idx)
train_df['item'] = train_df['item_id'].map(item2idx)

# Filter validation to known users/items, then map
val_df = val_df[val_df['user_id'].isin(user2idx) & val_df['item_id'].isin(item2idx)].copy()
val_df['user'] = val_df['user_id'].map(user2idx)
val_df['item'] = val_df['item_id'].map(item2idx)

num_users = train_df['user'].nunique()
num_items = train_df['item'].nunique()

# --- Dataset and DataLoader ---
class InteractionDataset(Dataset):
    def __init__(self, dataframe):
        self.users = torch.tensor(dataframe['user'].values, dtype=torch.long)
        self.items = torch.tensor(dataframe['item'].values, dtype=torch.long)

    def __len__(self):
        return len(self.users)

    def __getitem__(self, idx):
        return self.users[idx], self.items[idx]

train_dataset = InteractionDataset(train_df)
val_dataset   = InteractionDataset(val_df)

train_loader = DataLoader(train_dataset, batch_size=1024, shuffle=True)
val_loader   = DataLoader(val_dataset,   batch_size=1024)

# --- NCF Model ---
class NCF(nn.Module):
    def __init__(self, num_users, num_items, emb_size=32):
        super().__init__()
        self.user_emb = nn.Embedding(num_users, emb_size)
        self.item_emb = nn.Embedding(num_items, emb_size)
        self.fc = nn.Sequential(
            nn.Linear(2 * emb_size, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, user, item):
        u = self.user_emb(user)   # [B, emb_size]
        i = self.item_emb(item)   # [B, emb_size]
        x = torch.cat([u, i], dim=-1)  # [B, 2*emb_size]
        return self.fc(x).squeeze()     # [B]

model  = NCF(num_users, num_items)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)

optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
loss_fn   = nn.BCEWithLogitsLoss()

def sample_negatives(df, num_items, num_neg=1):
    """
    For each positive (user,item) in df, sample `num_neg` negative items per user.
    Returns a shuffled list of (user_idx, item_idx, label) tuples.
    """
    user_item_set = set(zip(df['user'], df['item']))
    neg_samples   = []
    pos_samples   = [(u, i, 1) for u, i in user_item_set]

    for (u, _) in user_item_set:
        for _ in range(num_neg):
            j = np.random.randint(num_items)
            while (u, j) in user_item_set:
                j = np.random.randint(num_items)
            neg_samples.append((u, j, 0))

    all_samples = pos_samples + neg_samples
    np.random.shuffle(all_samples)
    return all_samples

# --- Train Loop ---
EPOCHS = 5
for epoch in range(EPOCHS):
    model.train()
    samples = sample_negatives(train_df, num_items, num_neg=8)
    users, items, labels = zip(*samples)

    users  = torch.tensor(users, dtype=torch.long).to(device)
    items  = torch.tensor(items, dtype=torch.long).to(device)
    labels = torch.tensor(labels, dtype=torch.float32).to(device)

    preds = model(users, items)
    loss  = loss_fn(preds, labels)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    print(f"Epoch {epoch + 1}: loss = {loss.item():.4f}")

# --- Recommendation Helper Functions ---
def recommend_top_k(model, user_ids, k=10):
    """
    For each raw user_id in user_ids (string space), if seen in user2idx:
      1) Map to internal index, replicate that index across all items
      2) Compute scores = model(user_tensor, all_items_tensor)
      3) Take top k item indices, map back to raw item_ids
    Returns: dict { raw_user_id: [list of k raw_item_ids] }
    """
    model.eval()
    recs      = {}
    all_items = torch.arange(num_items).to(device)

    with torch.no_grad():
        for raw_uid in tqdm(user_ids, desc="Generating recommendations"):
            if raw_uid not in user2idx:
                continue
            user_idx   = user2idx[raw_uid]
            user_tensor = torch.tensor([user_idx] * num_items, dtype=torch.long).to(device)
            scores     = model(user_tensor, all_items)          # [num_items]
            topk_inds  = torch.topk(scores, k).indices.cpu().numpy()
            topk_raw   = [idx2item[i] for i in topk_inds]       # map back to raw IDs
            recs[raw_uid] = topk_raw

    return recs

def recall_at_k(preds, ground_truth, k=10):
    hits  = 0
    total = 0
    for u in tqdm(ground_truth, desc="Calculating recall"):
        if u not in preds:
            continue
        gt_items   = ground_truth[u]
        pred_items = preds[u][:k]
        hits  += len(set(pred_items) & set(gt_items))
        total += len(gt_items)
    final = hits / total if total > 0 else 0.0
    print(f"Total hits: {hits}, Total relevant: {total}, Recall@{k} = {final:.4f}")
    return final

# --- Evaluate on Validation Set ---
val_filtered = val_df[val_df['user'].isin(user2idx) & val_df['item'].isin(item2idx)]
ground_truth_val = val_filtered.groupby('user_id')['item_id'].apply(list).to_dict()
val_user_ids = val_filtered['user_id'].unique()

top_k_recs_val = recommend_top_k(model, val_user_ids, k=10)
recall_val = recall_at_k(top_k_recs_val, ground_truth_val, k=10)
print(f"Recall@10 on temporal validation set: {recall_val:.4f}")

# --- Evaluate on Test Set ---
test = test.sort_values(['user_id', 'item_id']).reset_index(drop=True)
seen_user_ids = set(user2idx.keys())
seen_item_ids = set(item2idx.keys())

test_filtered = test[test['user_id'].isin(seen_user_ids) & test['item_id'].isin(seen_item_ids)].copy()
test_filtered['user'] = test_filtered['user_id'].map(user2idx)
test_filtered['item'] = test_filtered['item_id'].map(item2idx)

ground_truth_test = test_filtered.groupby('user_id')['item_id'].apply(list).to_dict()
test_user_ids = test['user_id'].unique()

top_k_recs_test = recommend_top_k(model, test_user_ids, k=10)
recall_test = recall_at_k(top_k_recs_test, ground_truth_test, k=10)
print(f"Recall@10 on test set: {recall_test:.4f}")

# --- CREATE SUBMISSION FILE for NCF ---
# Identify submission users
submission_user_ids = sample_submission["user_id"].unique()

# Filter to only users seen during training
known_submission_user_ids = [
    uid for uid in submission_user_ids if uid in user2idx
]

# Generate top-10 recommendations
top_k_recs_submission = recommend_top_k(
    model,
    known_submission_user_ids,
    k=10
)

# Map back to raw IDs and format predictions
sample_preds_ids = {
    uid: top_k_recs_submission[uid]
    for uid in top_k_recs_submission
}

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
submission_df.to_csv('submission_ncf.csv', index=False)

print("Final submission saved: submission_ncf.csv")
