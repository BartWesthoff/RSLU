# %%
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
meta_data = pd.read_csv('data/item_meta.csv').drop(columns=['images', 'main_category', 'bought_together', 'videos', 'categories'])
meta_data['description'] = meta_data['description'].fillna('')
meta_data['features'] = meta_data['features'].fillna('')
meta_data['title'] = meta_data['title'].fillna('')
meta_data['content'] = meta_data['title'] + ' ' + meta_data['description'] + ' ' + meta_data['features']
# sample_submission = pd.read_csv('data/sample_submission.csv')
df_train = pd.read_csv('data/train.csv')
test = pd.read_csv('data/test.csv')
# create 1 big train set
# train = pd.concat([train, test], axis=0)

# %%
# print(len(set(train['user_id']).intersection(set(sample_submission['user_id'])))) # 892
# print(len(set(train['user_id']).intersection(set(sample_submission['user_id'])))) # 892
print(len(set(df_train['user_id']).intersection(set(test['user_id']))))  # 1836
print(test['user_id'].nunique(),df_train['user_id'].nunique()) # 1836 323625

# %%
# test_user_ids = sample_submission['ID'].unique()
# len(test_user_ids)

# %%
# test_user_ids_invalid = set(test_user_ids) - set(train['user_id'].unique())
# len(test_user_ids_invalid) # 0

# %%
# df = pd.merge(train, meta_data, on='item_id', how='left')

# %%
user_encoder = LabelEncoder()
item_encoder = LabelEncoder()
df_train['user'] = user_encoder.fit_transform(df['user_id'])
df_train['item'] = item_encoder.fit_transform(df['item_id'])

num_users = df_train['user'].nunique()
num_items = df_train['item'].nunique()

class InteractionDataset(Dataset):
    def __init__(self, dataframe):
        self.users = torch.tensor(dataframe['user'].values, dtype=torch.long)
        self.items = torch.tensor(dataframe['item'].values, dtype=torch.long)

    def __len__(self):
        return len(self.users)

    def __getitem__(self, idx):
        return self.users[idx], self.items[idx]

train_df, val_df = train_test_split(df_train[['user', 'item']], test_size=0.1, random_state=42)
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

# %%
test_user_ids_invalid = set(test['user_id'].unique()) - set(train_df['user'].unique())
len(test_user_ids_invalid)

# %%
# Simple train loop
EPOCHS = 10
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

# %%
def recommend_top_k(model, user_ids, k=10):
    model.eval()
    all_items = torch.arange(num_items).to(device)
    user_tensor = torch.tensor(user_ids).to(device)
    recs = {}
    with torch.no_grad():
        for user in user_tensor:
            user_batch = user.repeat(num_items)
            scores = model(user_batch, all_items)
            topk_items = torch.topk(scores, k).indices.cpu().numpy()
            recs[int(user.item())] = item_encoder.inverse_transform(topk_items)
    return recs

# %%
def recall_at_k(preds, ground_truth, k=10):
    hits = 0
    for u in ground_truth:
        if u not in preds:
            continue
        gt_items = ground_truth[u]
        pred_items = preds[u][:k]
        hits += len(set(pred_items) & set(gt_items))
    total = sum(len(v) for v in ground_truth.values())
    return hits / total if total > 0 else 0.0
test = test.sort_values(['user_id', 'item_id']).reset_index(drop=True)
seen_user_ids = set(user_encoder.classes_)
test_user_ids = test['user_id'].unique()
top_k_recs = recommend_top_k(model, test_user_ids,k=10)
test_encoded = test.copy()
test_encoded = test_encoded[test_encoded['user_id'].isin(seen_user_ids)]
test_encoded = test_encoded[test_encoded['item_id'].isin(item_encoder.classes_)]
test_encoded['user'] = user_encoder.transform(test_encoded['user_id'])
test_encoded['item'] = item_encoder.transform(test_encoded['item_id'])
ground_truth = test_encoded.groupby('user')['item'].apply(list).to_dict()
recall = recall_at_k(top_k_recs, ground_truth, k=10)
print(f"Recall@10 on test set: {recall:0.4f}")
len(top_k_recs)


