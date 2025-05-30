import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# --- Load Data ---
meta_data = pd.read_csv('assignment3/data/item_meta.csv').drop(
    columns=['images', 'main_category', 'bought_together', 'videos', 'categories']
)
meta_data['description'] = meta_data['description'].fillna('')
meta_data['features'] = meta_data['features'].fillna('')
meta_data['title'] = meta_data['title'].fillna('')
meta_data['content'] = meta_data['title'] + ' ' + meta_data['description'] + ' ' + meta_data['features']

sample_submission = pd.read_csv('assignment3/data/sample_submission.csv')
df = pd.read_csv('assignment3/data/train.csv')  # Main interaction data
test = pd.read_csv('assignment3/data/test.csv')  # For leaderboard, not used in splitting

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
val_df = pd.concat(val_rows, axis=0).reset_index(drop=True)

print("Train shape:", train_df.shape)
print("Validation shape:", val_df.shape)

# --- Remap User/Item Indices using only training data ---
sorted_item_ids = sorted(train_df['item_id'].unique())
sorted_user_ids = sorted(train_df['user_id'].unique())
user2idx = {uid: idx for idx, uid in enumerate(sorted_user_ids)}
item2idx = {iid: idx for idx, iid in enumerate(sorted_item_ids)}
idx2user = {idx: uid for idx, uid in enumerate(sorted_user_ids)}
idx2item = {idx: iid for idx, iid in enumerate(sorted_item_ids)}

train_df['user'] = train_df['user_id'].map(user2idx)
train_df['item'] = train_df['item_id'].map(item2idx)
val_df = val_df[val_df['user_id'].isin(user2idx) & val_df['item_id'].isin(item2idx)]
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
val_dataset = InteractionDataset(val_df)
train_loader = DataLoader(train_dataset, batch_size=1024, shuffle=True)
# val_loader = DataLoader(val_dataset, batch_size=1024)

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
        u = self.user_emb(user)
        i = self.item_emb(item)
        x = torch.cat([u, i], dim=-1)
        return self.fc(x).squeeze()

model = NCF(num_users, num_items)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005)
loss_fn = nn.BCEWithLogitsLoss()

def sample_negatives(df, num_items, num_neg=1):
    user_item_set = set(zip(df['user'], df['item']))
    neg_samples = []
    for (u, _) in user_item_set:
        for _ in range(num_neg):
            j = np.random.randint(num_items)
            while (u, j) in user_item_set:
                j = np.random.randint(num_items)
            neg_samples.append((u, j, 0))
    pos_samples = [(u, i, 1) for u, i in user_item_set]
    all_samples = pos_samples + neg_samples
    np.random.shuffle(all_samples)
    return all_samples

test_user_ids_invalid = set(test['user_id'].unique()) - set(train_df['user'].unique())
len(test_user_ids_invalid)

# Simple train loop
EPOCHS = 5
for epoch in range(EPOCHS):
    model.train()
    samples = sample_negatives(train_df, num_items, num_neg=2)
    users, items, labels = zip(*samples)
    users = torch.tensor(users).to(device)
    items = torch.tensor(items).to(device)
    labels = torch.tensor(labels, dtype=torch.float32).to(device)

    preds = model(users, items)
    loss = loss_fn(preds, labels)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    print(f"Epoch {epoch + 1}: loss = {loss.item():.4f}")


def recommend_top_k(model, user_ids, k=10):
    model.eval()
    recs = {}
    all_items = torch.arange(len(item2idx)).to(device)

    with torch.no_grad():
        for raw_uid in tqdm(user_ids, desc="Generating recommendations"):
            if raw_uid not in user2idx:
                continue  
            user_idx = user2idx[raw_uid]
            user_tensor = torch.tensor([user_idx] * len(item2idx)).to(device)
            scores = model(user_tensor, all_items)
            topk_indices = torch.topk(scores, k).indices.cpu().numpy()
            topk_raw_item_ids = [idx2item[i] for i in topk_indices]
            recs[raw_uid] = topk_raw_item_ids
    return recs

def recall_at_k(preds, ground_truth, k=10):
    hits = 0
    total = 0
    for u in tqdm(ground_truth, desc="Calculating recall"):
        if u not in preds:
            continue
        gt_items = ground_truth[u]
        pred_items = preds[u][:k]
        hits += len(set(pred_items) & set(gt_items))
        total += len(gt_items)
    print(f"Total hits: {hits}, Total relevant: {total}, Final recall: {hits / total if total > 0 else 0.0:.4f}")
    return hits / total if total > 0 else 0.0

print(len(idx2item), num_items)
print(set(range(num_items)) - set(idx2item.keys()))

val_filtered = val_df[val_df['user'].isin(user2idx) & val_df['item'].isin(item2idx)]
ground_truth_val = val_filtered.groupby('user_id')['item_id'].apply(list).to_dict()
val_user_ids = val_filtered['user_id'].unique()
top_k_recs_val = recommend_top_k(model, val_user_ids, k=10)
recall_val = recall_at_k(top_k_recs_val, ground_truth_val, k=10)
print(f"Recall@10 on temporal validation set: {recall_val:.4f}")


test = test.sort_values(['user_id', 'item_id']).reset_index(drop=True)
seen_user_ids = set(user2idx.keys())
seen_item_ids = set(item2idx.keys())

# Filter to known users/items
test_filtered = test[test['user_id'].isin(seen_user_ids) & test['item_id'].isin(seen_item_ids)]

# Map to indices
test_filtered['user'] = test_filtered['user_id'].map(user2idx)
test_filtered['item'] = test_filtered['item_id'].map(item2idx)

# Build ground truth in raw ID space (to match predictions)
ground_truth = test_filtered.groupby('user_id')['item_id'].apply(list).to_dict()

# Generate predictions
test_user_ids = test['user_id'].unique()
top_k_recs = recommend_top_k(model, test_user_ids, k=10)
# Evaluate
recall = recall_at_k(top_k_recs, ground_truth, k=10)
print(f"Recall@10 on test set: {recall:.4f}")
