import os
import zipfile
import urllib
import random
import numpy as np
import pandas as pd
from tqdm import tqdm
import optuna
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split


SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_movielens_1m(data_dir='data'):
    zip_url = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
    zip_path = os.path.join(data_dir, "ml-1m.zip")
    extract_path = os.path.join(data_dir, "ml-1m")
    
    # Check if already extracted
    if not os.path.exists(extract_path):
        os.makedirs(data_dir, exist_ok=True)
        print("Downloading MovieLens 1M dataset...")
        urllib.request.urlretrieve(zip_url, zip_path)
        print("Download complete. Extracting...")
        
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(data_dir)
        print("Extraction complete.")
    else:
        print("MovieLens 1M dataset already exists.")
    
    # Load data
    encoding = "ISO-8859-1"
    movies_df = pd.read_csv(
        os.path.join(extract_path, "movies.dat"), sep="::", engine="python",
        header=None, names=["MovieID", "Title", "Genres"], encoding=encoding
    ).set_index("MovieID")

    ratings_df = pd.read_csv(
        os.path.join(extract_path, "ratings.dat"), sep="::", engine="python",
        header=None, names=["UserID", "MovieID", "Rating", "Timestamp"], encoding=encoding
    ).set_index(["UserID", "MovieID"])

    users_df = pd.read_csv(
        os.path.join(extract_path, "users.dat"), sep="::", engine="python",
        header=None, names=["UserID", "Gender", "Age", "Occupation", "Zip-code"], encoding=encoding
    ).set_index("UserID")
    return movies_df, ratings_df, users_df


def preprocess_movielens_1m(data_dir='data', seed=42):
    # Load data
    movies_df, ratings_df, users_df = load_movielens_1m(data_dir)
    ratings_df = ratings_df.reset_index()
    ratings_df['label'] = (ratings_df['Rating'] >= 4).astype(int)
    interactions = ratings_df[['UserID', 'MovieID', 'label']]

    # Generate negative samples
    all_users = interactions['UserID'].unique()
    all_items = set(movies_df.index)
    
    negatives = []
    user_pos_items = interactions[interactions['label'] == 1].groupby('UserID')['MovieID'].apply(set)

    for user in all_users:
        pos_items = user_pos_items.get(user, set())
        neg_items = list(all_items - pos_items)
        sampled_negatives = np.random.choice(neg_items, size=len(pos_items), replace=False)
        for item in sampled_negatives:
            negatives.append([user, item, 0])
    
    negatives_df = pd.DataFrame(negatives, columns=['UserID', 'MovieID', 'label'])

    implicit_df = pd.concat([
        interactions[interactions['label'] == 1][['UserID', 'MovieID', 'label']],
        negatives_df
    ], ignore_index=True)

    implicit_df = implicit_df.sample(frac=1, random_state=seed).reset_index(drop=True)

    # Split into train, validation, and test
    RATIOS = {"train": 0.7, "val": 0.15, "test": 0.15}
    train, temp = train_test_split(implicit_df, test_size=1 - RATIOS["train"], random_state=seed)
    val, test = train_test_split(temp, test_size=RATIOS["test"] / (RATIOS["test"] + RATIOS["val"]), random_state=seed
    )
    return train, val, test

train, val, test = preprocess_movielens_1m()
train.head()


class NCFDataset(Dataset):
    def __init__(self, df, user2idx, item2idx):
        self.users = df['UserID'].map(user2idx).values
        self.items = df['MovieID'].map(item2idx).values
        self.labels = df['label'].values.astype(np.float32)

    def __len__(self):
        return len(self.users)

    def __getitem__(self, idx):
        return self.users[idx], self.items[idx], self.labels[idx]

# Map user/item IDs to indices
user2idx = {u: i for i, u in enumerate(train['UserID'].unique())}
item2idx = {i: j for j, i in enumerate(train['MovieID'].unique())}


class NCF(nn.Module):
    def __init__(self, num_users, num_items, emb_dim, mlp1, mlp2, dropout):
        super().__init__()
        self.user_embedding_GMF = nn.Embedding(num_users, emb_dim)
        self.item_embedding_GMF = nn.Embedding(num_items, emb_dim)
        self.user_embedding_MLP = nn.Embedding(num_users, emb_dim)
        self.item_embedding_MLP = nn.Embedding(num_items, emb_dim)

        self.mlp_fc1 = nn.Linear(emb_dim * 2, mlp1)
        self.mlp_bn1 = nn.BatchNorm1d(mlp1)
        self.dropout1 = nn.Dropout(dropout)

        self.mlp_fc2 = nn.Linear(mlp1, mlp2)
        self.mlp_bn2 = nn.BatchNorm1d(mlp2)
        self.dropout2 = nn.Dropout(dropout)

        self.output = nn.Linear(emb_dim + mlp2, 1)
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Embedding):
                nn.init.xavier_uniform_(module.weight)
            elif isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, user, item):
        gmf = self.user_embedding_GMF(user) * self.item_embedding_GMF(item)
        mlp = torch.cat([
            self.user_embedding_MLP(user),
            self.item_embedding_MLP(item)
        ], dim=-1)
        mlp = self.dropout1(F.relu(self.mlp_bn1(self.mlp_fc1(mlp))))
        mlp = self.dropout2(F.relu(self.mlp_bn2(self.mlp_fc2(mlp))))
        out = self.output(torch.cat([gmf, mlp], dim=-1))
        return torch.sigmoid(out).squeeze()


def train_model(model, train_loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    for user, item, label in tqdm(train_loader):
        user, item, label = user.to(device), item.to(device), label.to(device)
        optimizer.zero_grad()
        preds = model(user, item)
        loss = criterion(preds, label)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(train_loader)


def ndcg_at_k(r, k=10):
    r = np.asarray(r)[:k]
    if r.size == 0: return 0.0
    dcg = np.sum(r / np.log2(np.arange(2, r.size + 2)))
    ideal_r = np.sort(r)[::-1]
    idcg = np.sum(ideal_r / np.log2(np.arange(2, ideal_r.size + 2)))
    return dcg / idcg if idcg > 0 else 0.0


def validate_model_loss(model, val_loader, criterion, device):
    model.eval()
    total_loss = 0
    with torch.no_grad():
        for user, item, label in val_loader:
            user, item, label = user.to(device), item.to(device), label.to(device)
            preds = model(user, item)
            loss = criterion(preds, label)
            total_loss += loss.item()
    return total_loss / len(val_loader)


def recall_at_k(r, k=10):
    r = np.asarray(r)
    num_relevant = np.sum(r)  
    if num_relevant == 0: 
        return 0.0  

    return np.sum(r[:k]) / num_relevant 

def evaluate_recall_ndcg(model, df, user2idx, item2idx, device, k=10):
    model.eval()
    recalls, ndcgs = [], []

    for user_id in df['UserID'].unique():
        pos_items = df[(df['UserID'] == user_id) & (df['label'] == 1)]['MovieID'].tolist()
        neg_items = df[(df['UserID'] == user_id) & (df['label'] == 0)]['MovieID'].tolist()
        if not pos_items or not neg_items:
            continue

        items = pos_items + neg_items
        labels = [1] * len(pos_items) + [0] * len(neg_items)

        user_tensor = torch.LongTensor([user2idx[user_id]] * len(items)).to(device)
        item_tensor = torch.LongTensor([item2idx[i] for i in items]).to(device)

        with torch.no_grad(): # No need to compute gradients
            scores = model(user_tensor, item_tensor).cpu().numpy()

        ranked_labels = np.array(labels)[np.argsort(scores)[::-1]]
        recalls.append(recall_at_k(ranked_labels, k))
        ndcgs.append(ndcg_at_k(ranked_labels, k))

    return np.mean(recalls), np.mean(ndcgs)


# Optuna objective function
def objective(trial):
    emb_dim = trial.suggest_categorical("emb_dim", [32, 64, 128])
    mlp1 = trial.suggest_categorical("mlp1", [64, 128, 256])
    mlp2 = trial.suggest_categorical("mlp2", [32, 64, 128])
    dropout = trial.suggest_float("dropout", 0.1, 0.5)
    lr = trial.suggest_loguniform("lr", 1e-4, 1e-2)

    model = NCF(len(user2idx), len(item2idx), emb_dim, mlp1, mlp2, dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCELoss()

    train_loader = DataLoader(NCFDataset(train, user2idx, item2idx), batch_size=1024, shuffle=True)
    val_loader = DataLoader(NCFDataset(val, user2idx, item2idx), batch_size=1024, shuffle=False)

    best_val_loss = float('inf')
    best_model_state = None
    wait = 0
    patience = 3

    for epoch in range(30):
        train_model(model, train_loader, optimizer, criterion, device)
        val_loss = validate_model_loss(model, val_loader, criterion, device)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = model.state_dict()
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_model_state)
    val_recall, val_ndcg = evaluate_recall_ndcg(model, val, user2idx, item2idx, device)

    return val_ndcg  # Use NDCG@10 for Optuna optimization

# Run Optuna study
study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=20)
print("Best hyperparameters:", study.best_params)


# Final test evaluation
best_params = study.best_params
final_model = NCF(
    len(user2idx), len(item2idx),
    best_params["emb_dim"], best_params["mlp1"], best_params["mlp2"], best_params["dropout"]
).to(device)

final_model.load_state_dict(torch.load("best_model.pth")) if os.path.exists("best_model.pth") else None
train_loader = DataLoader(NCFDataset(train, user2idx, item2idx), batch_size=1024, shuffle=True)
optimizer = torch.optim.Adam(final_model.parameters(), lr=best_params["lr"])
criterion = nn.BCELoss()

# Optionally retrain on train+val
train_val = pd.concat([train, val])
train_val_loader = DataLoader(NCFDataset(train_val, user2idx, item2idx), batch_size=1024, shuffle=True)
for epoch in range(5):
    train_model(final_model, train_val_loader, optimizer, criterion, device)

test_recall, test_ndcg = evaluate_recall_ndcg(final_model, test, user2idx, item2idx, device)
print(f"\nTest Recall@10: {test_recall:.4f}, NDCG@10: {test_ndcg:.4f}")

# Plot Results
# Filter out only completed trials
completed_trials = [trial for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE]

trial_numbers = [trial.number for trial in completed_trials]
objective_values = [trial.value for trial in completed_trials]

# Compute best-so-far values
best_so_far = []
current_best = float("-inf")
for ndcg in objective_values:
    current_best = max(current_best, ndcg)
    best_so_far.append(current_best)

plt.figure(figsize=(10, 6))
plt.scatter(trial_numbers, objective_values, marker='o', label="Trial Objective")
plt.plot(trial_numbers, best_so_far, color='red', linestyle='--', label="Best So Far")
plt.xticks(range(20))
plt.xlabel("Trial Number")
plt.ylabel("Objective Value (NDCG@10)")
plt.title("Optimization Results")
plt.grid(True)
plt.legend()
plt.show()

# Compute hyperparameter importances using Optuna's built-in function.
param_importances = optuna.importance.get_param_importances(study)

# Extract parameter names and their importance values.
params = list(param_importances.keys())
importance_values = list(param_importances.values())

plt.figure(figsize=(10, 6))
plt.bar(params, importance_values, color='skyblue')
plt.ylim(0, 1)
plt.xlabel("Hyperparameter")
plt.ylabel("Importance")
plt.title("Hyperparameter Importances")
plt.grid(True, axis='y', linestyle='--', alpha=0.7)
plt.show()