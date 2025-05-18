import os
import zipfile
import urllib.request
import pandas as pd
from tqdm import tqdm
import optuna
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
import pickle
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from transformers import BertModel, BertConfig
from transformers import get_scheduler
from sklearn.preprocessing import LabelEncoder
MAX_SEQ_LEN = 20  # fixed sequence length

def ndcg_at_k(r, k=10):
    r = np.asarray(r)[:k]
    if r.size == 0:
        return 0.0
    dcg = np.sum(r / np.log2(np.arange(2, r.size + 2)))
    ideal_r = np.sort(r)[::-1]
    idcg = np.sum(ideal_r / np.log2(np.arange(2, ideal_r.size + 2)))
    return dcg / idcg if idcg > 0 else 0.0

def recall_at_k(r, k=10):
    r = np.asarray(r)[:k]
    num_relevant = np.sum(r)
    if num_relevant == 0:
        return 0.0
    return np.sum(r[:k]) / num_relevant

def validate_model_loss(model, val_loader, criterion, device):
    model.eval()
    total_loss = 0
    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch['input_ids'].to(device)
            labels = batch['labels'].to(device)
            attention_mask = batch['attention_mask'].to(device)

            outputs = model(input_ids, attention_mask)
            loss = criterion(outputs.view(-1, outputs.size(-1)), labels.view(-1))
            total_loss += loss.item()
    return total_loss / len(val_loader)

def evaluate_ndcg_and_recall(model, dataloader, device='cuda'):
    model.eval()
    ndcg_scores = []
    recall_scores = []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch['input_ids'].to(device)
            labels = batch['labels'].to(device)
            attention_mask = batch['attention_mask'].to(device)

            logits = model(input_ids, attention_mask)
            top_k = torch.topk(logits, k=10, dim=-1).indices

            for i in range(input_ids.size(0)):
                true_pos = (labels[i] != -100).nonzero(as_tuple=True)[0]
                for pos in true_pos:
                    true_item = labels[i][pos].item()
                    preds = top_k[i][pos].tolist()
                    relevance = [1 if x == true_item else 0 for x in preds]
                    ndcg_scores.append(ndcg_at_k(relevance))
                    recall_scores.append(recall_at_k(relevance))

    return np.mean(ndcg_scores), np.mean(recall_scores)

def load_movielens_1m(data_dir='data'):
    zip_url = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
    zip_path = os.path.join(data_dir, "ml-1m.zip")
    extract_path = os.path.join(data_dir, "ml-1m")

    if not os.path.exists(extract_path):
        os.makedirs(data_dir, exist_ok=True)
        urllib.request.urlretrieve(zip_url, zip_path)
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(data_dir)

    encoding = "ISO-8859-1"
    movies_df = pd.read_csv(os.path.join(extract_path, "movies.dat"), sep="::", engine="python", header=None, names=["MovieID", "Title", "Genres"], encoding=encoding).set_index("MovieID")
    ratings_df = pd.read_csv(os.path.join(extract_path, "ratings.dat"), sep="::", engine="python", header=None, names=["UserID", "MovieID", "Rating", "Timestamp"], encoding=encoding).set_index(["UserID", "MovieID"])
    users_df = pd.read_csv(os.path.join(extract_path, "users.dat"), sep="::", engine="python", header=None, names=["UserID", "Gender", "Age", "Occupation", "Zip-code"], encoding=encoding).set_index("UserID")
    return movies_df, ratings_df, users_df

def pad_or_truncate(seq, max_len=MAX_SEQ_LEN, pad_val=0):
    if len(seq) >= max_len:
        return seq[-max_len:]
    else:
        return seq + [pad_val] * (max_len - len(seq)) 
    # return seq[-max_len:] if len(seq) >= max_len else seq + [pad_val] * (max_len - len(seq)) # dit is de originele maar ik vind hem minder duidelijk

def preprocess_movielens_1m(data_dir='data', seed=42):
    movies_df, ratings_df, users_df = load_movielens_1m(data_dir)
    ratings_df = ratings_df[ratings_df['Rating'] >= 4]
    ratings_df = ratings_df.reset_index()
    item_encoder = LabelEncoder()
    # weet niet of dit goed is?
    # "Bert expects the input to be in the form of token IDs, so we need to convert the movie IDs to token IDs."
    # Your input sequences come from ratings_df['MovieID'], which likely contains raw MovieLens IDs (e.g., 1, 2, 31, 1129, 134) (dit klopt!) — meaning you're directly feeding item IDs like 1129 into BERT.
    # 💥 That's a problem! BERT expects input IDs to be 0-based and contiguous.
    ratings_df['MovieID'] = item_encoder.fit_transform(ratings_df['MovieID']) # zero based voor bert model

    ratings_df = ratings_df.sort_values(by=['UserID', 'Timestamp'])
    user_sequences = ratings_df.groupby('UserID')['MovieID'].apply(list)
    user_sequences = user_sequences[user_sequences.apply(len) >= 5]
    user_sequences = user_sequences.apply(lambda seq: pad_or_truncate(seq, MAX_SEQ_LEN))
    all_user_ids = user_sequences.index.tolist()
    np.random.seed(seed)
    np.random.shuffle(all_user_ids)

    RATIOS = {"train": 0.7, "val": 0.15, "test": 0.15}
    train_users, temp = train_test_split(all_user_ids, test_size=1 - RATIOS["train"], random_state=seed)
    val_users, test_users = train_test_split(temp, test_size=RATIOS["test"] / (RATIOS["test"] + RATIOS["val"]), random_state=seed)
    train = user_sequences.loc[train_users].reset_index().rename(columns={'UserID': 'user_id', 0: 'sequence', "MovieID": "sequence"})
    val = user_sequences.loc[val_users].reset_index().rename(columns={'UserID': 'user_id', 0: 'sequence', "MovieID": "sequence"})
    test = user_sequences.loc[test_users].reset_index().rename(columns={'UserID': 'user_id', 0: 'sequence', "MovieID": "sequence"})
    return train, val, test

# import torch
# import torch.nn as nn
# import torch.nn.functional as F

# class BERT4Rec(nn.Module):
#     def __init__(self, num_items, hidden_size=256, num_layers=2, num_heads=4, max_seq_len=20, dropout=0.2):
#         super().__init__()
#         self.item_embedding = nn.Embedding(num_items + 1, hidden_size)
#         self.position_embedding = nn.Embedding(max_seq_len, hidden_size)
#         self.layers = nn.ModuleList([
#             nn.TransformerEncoderLayer(
#                 d_model=hidden_size,
#                 nhead=num_heads,
#                 dim_feedforward=hidden_size * 4,
#                 dropout=dropout,
#                 activation='gelu',
#                 batch_first=True
#             ) for _ in range(num_layers)
#         ])
#         self.dropout = nn.Dropout(dropout)
#         self.norm = nn.LayerNorm(hidden_size)
#         self.output = nn.Linear(hidden_size, num_items)
#         self.max_seq_len = max_seq_len

#     def forward(self, input_ids, attention_mask=None):
#         batch_size, seq_len = input_ids.size()
#         positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(batch_size, -1)
#         if attention_mask is not None:
#             positions = positions * attention_mask 

#         item_embeds = self.item_embedding(input_ids)
#         pos_embeds = self.position_embedding(positions)
#         x = self.dropout(item_embeds + pos_embeds)

#         for layer in self.layers:
#             x = layer(x, src_key_padding_mask=(attention_mask == 0) if attention_mask is not None else None)

#         x = self.norm(x)
#         logits = self.output(x)
#         return logits 


# https://huggingface.co/docs/transformers/v4.51.3/en/model_doc/bert#transformers.BertModel
# versie klopt niet maar info wel accuraat
# ff kijken of al die requirments al in het BertModel zitten
# stuk sneller en geen performance bugs
class BERT4Rec(nn.Module):
    def __init__(self, num_items, hidden_size=256, num_layers=2, num_heads=4, max_seq_len=20, dropout=0.2):
        super().__init__()
        self.max_seq_len = max_seq_len
        config = BertConfig(
            vocab_size=num_items+1,
            hidden_size=hidden_size,
            num_attention_heads=num_heads,
            num_hidden_layers=num_layers,
            max_position_embeddings=max_seq_len,
            hidden_dropout_prob=dropout,
            attention_probs_dropout_prob=dropout,
        )
        self.bert = BertModel(config)
        self.output = nn.Linear(hidden_size, num_items)

    def forward(self, input_ids, attention_mask=None):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        logits = self.output(out.last_hidden_state)  # shape: [B, T, num_items+1]
        return logits
    

def mask_sequence(seq, mask_token_id):
    input_ids = seq[:-1] + [mask_token_id]
    labels = [-100] * (len(seq) - 1) + [seq[-1]]
    return input_ids, labels

class BERT4RecDataset(Dataset):
    def __init__(self, df, num_items, mask_token_id):
        self.df = df
        self.num_items = num_items
        self.mask_token_id = mask_token_id

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        seq = self.df.iloc[idx]['sequence']
        input_ids, labels = mask_sequence(seq, self.mask_token_id)
        attention_mask = [1 if token != 0 else 0 for token in input_ids] # kan alleen if token != 0 maar is lelijk
        return {
            'input_ids': torch.tensor(input_ids),
            'labels': torch.tensor(labels),
            'attention_mask': torch.tensor(attention_mask)
        }

def train_bert4rec(model, train_loader, val_loader, num_epochs=10, lr=1e-4, patience=3, device='cuda'):
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    total_steps = len(train_loader) * num_epochs
    # scheduler = get_scheduler("linear", optimizer=optimizer, num_training_steps=total_steps,num_warmup_steps=50)
    scheduler = get_scheduler("linear", optimizer=optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps)
    criterion = nn.CrossEntropyLoss(ignore_index=-100)

    best_ndcg = -float('inf')
    patience_counter = 0

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        for batch in train_loader:
            input_ids = batch['input_ids'].to(device)
            labels = batch['labels'].to(device)
            attention_mask = batch['attention_mask'].to(device)

            outputs = model(input_ids, attention_mask)
            loss = criterion(outputs.view(-1, outputs.size(-1)), labels.view(-1))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

        print(f"Epoch {epoch + 1}, Train Loss: {total_loss / len(train_loader):.4f}")
        val_ndcg, val_recall = evaluate_ndcg_and_recall(model, val_loader, device)
        print(f"Validation NDCG@10: {val_ndcg:.4f}, Recall@10: {val_recall:.4f}")

        if val_ndcg > best_ndcg:
            best_ndcg = val_ndcg
            patience_counter = 0
            torch.save(model.state_dict(), "best_model.pt")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print("Early stopping.")
                break

data_dir = 'data'
# moet beter kunnen met 2x data inladen
ratings_df = pd.read_csv('data/ml-1m/ratings.dat', sep='::', engine='python', header=None, names=['UserID', 'MovieID', 'Rating', 'Timestamp'])
train, val, test = preprocess_movielens_1m(data_dir)

num_items = ratings_df['MovieID'].nunique()
mask_token_id = num_items
train_dataset = BERT4RecDataset(train, num_items, mask_token_id)
val_dataset = BERT4RecDataset(val, num_items, mask_token_id)
test_dataset = BERT4RecDataset(test, num_items, mask_token_id)
train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=256)
test_loader = DataLoader(test_dataset, batch_size=256)
configs = [
    {'hidden_size': 128, 'num_layers': 2, 'dropout': 0.2, 'lr': 1e-3},
    # {'hidden_size': 256, 'num_layers': 4, 'dropout': 0.2, 'lr': 1e-3},
    # {'hidden_size': 256, 'num_layers': 8, 'dropout': 0.3, 'lr': 1e-3},
    # {'hidden_size': 512, 'num_layers': 8, 'dropout': 0.1, 'lr': 1e-4},
    # {'hidden_size': 512, 'num_layers': 16, 'dropout': 0.1, 'lr': 1e-4},
]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
# TODO idee om nog genres toe te voegen
for config in configs:
    print(f"\nTraining with config: {config}")
    model = BERT4Rec(num_items, hidden_size=config['hidden_size'], num_layers=config['num_layers'], dropout=config['dropout'])
    train_bert4rec(model, train_loader, val_loader, device=device, num_epochs=30, lr=config['lr'], patience=10)

    model.load_state_dict(torch.load("best_model.pt"))
    test_ndcg, test_recall = evaluate_ndcg_and_recall(model, test_loader, device)
    print(f"Test NDCG@10: {test_ndcg:.4f}, Test Recall@10: {test_recall:.4f}")