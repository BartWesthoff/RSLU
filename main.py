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
MAX_SEQ_LEN = 20  # fixed sequence length

def pad_or_truncate(seq, max_len=MAX_SEQ_LEN, pad_val=0):
        if len(seq) >= max_len:
            return seq[-max_len:]  # keep most recent
        else:
            return [pad_val] * (max_len - len(seq)) + seq  # pad on the left
def preprocess_movielens_1m(data_dir='data', seed=42):
    movies_df, ratings_df, users_df = load_movielens_1m(data_dir)
    ratings_df['Rating'] = ratings_df['Rating'].apply(lambda x: 1 if x > 3 else 0)
    ratings_df = ratings_df.reset_index()
    from sklearn.preprocessing import LabelEncoder
    item_encoder = LabelEncoder()

    # weet niet of dit goed is?
    # "Bert expects the input to be in the form of token IDs, so we need to convert the movie IDs to token IDs."
    # Your input sequences come from ratings_df['MovieID'], which likely contains raw MovieLens IDs (e.g., 1, 2, 31, 1129, 134) (dit klopt!) — meaning you're directly feeding item IDs like 1129 into BERT.
    # 💥 That's a problem! BERT expects input IDs to be 0-based and contiguous.
    ratings_df['MovieID'] = item_encoder.fit_transform(ratings_df['MovieID'])

    ratings_df = ratings_df.sort_values(by=['UserID', 'Timestamp']) # sort by time

    user_sequences = ratings_df.groupby('UserID')['MovieID'].apply(list)
    user_sequences = user_sequences[user_sequences.apply(len) >= 5] # remove less than 5 interactions
    user_sequences = user_sequences.apply(lambda seq: pad_or_truncate(seq, MAX_SEQ_LEN))
    all_user_ids = user_sequences.index.tolist()
    np.random.seed(seed)
    np.random.shuffle(all_user_ids)

    RATIOS = {"train": 0.7, "val": 0.15, "test": 0.15}
    train_users, temp = train_test_split(all_user_ids, test_size=1 - RATIOS["train"], random_state=seed)
    val_users, test_users = train_test_split(temp, test_size=RATIOS["test"] / (RATIOS["test"] + RATIOS["val"]), random_state=seed
    )
    train = user_sequences.loc[train_users].reset_index().rename(columns={'UserID': 'user_id', 0: 'sequence', "MovieID": "sequence"})
    val = user_sequences.loc[val_users].reset_index().rename(columns={'UserID': 'user_id', 0: 'sequence', "MovieID": "sequence"})
    test = user_sequences.loc[test_users].reset_index().rename(columns={'UserID': 'user_id', 0: 'sequence', "MovieID": "sequence"})

    return train, val, test

# https://huggingface.co/docs/transformers/v4.51.3/en/model_doc/bert#transformers.BertModel
# versie klopt niet maar info wel accuraat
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

def mask_sequence(seq, mask_token_id, mask_prob=0.15):
    input_ids, labels = [], []

    for token in seq:
        if token == 0:
            input_ids.append(0)
            labels.append(-100)  # padding token
        elif np.random.rand() < mask_prob:
            input_ids.append(mask_token_id)
            labels.append(token)
        else:
            input_ids.append(token)
            labels.append(-100)
    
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
        attention_mask = [1 if token != 0 else 0 for token in input_ids]
        
        return {
            'input_ids': torch.tensor(input_ids),
            'labels': torch.tensor(labels),
            'attention_mask': torch.tensor(attention_mask)
        }

def train_bert4rec(model, train_loader, val_loader, num_epochs=10, lr=1e-4, patience=3, device='cuda'):
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = get_scheduler("linear", optimizer=optimizer, num_warmup_steps=0, num_training_steps=len(train_loader)*num_epochs)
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
        
        val_ndcg = evaluate_ndcg(model, val_loader, device)
        print(f"Validation NDCG@10: {val_ndcg:.4f}")
        
        if val_ndcg > best_ndcg:
            best_ndcg = val_ndcg
            patience_counter = 0
            torch.save(model.state_dict(), "best_model.pt")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print("Early stopping.")
                break

def evaluate_ndcg(model, dataloader, device='cuda'):
    model.eval()
    ndcg_scores = []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch['input_ids'].to(device)
            labels = batch['labels'].to(device)
            attention_mask = batch['attention_mask'].to(device)

            logits = model(input_ids, attention_mask)
            top_k = torch.topk(logits, k=10, dim=-1).indices  # [B, T, 10]

            for i in range(input_ids.size(0)):
                true_pos = (labels[i] != -100).nonzero(as_tuple=True)[0]
                for pos in true_pos:
                    true_item = labels[i][pos].item()
                    if true_item in top_k[i][pos]:
                        rank = (top_k[i][pos] == true_item).nonzero(as_tuple=True)[0].item()
                        ndcg_scores.append(1 / np.log2(rank + 2))
                    else:
                        ndcg_scores.append(0)

    return np.mean(ndcg_scores)

ratings_df = pd.read_csv('data/ml-1m/ratings.dat', sep='::', engine='python', header=None, names=['UserID', 'MovieID', 'Rating', 'Timestamp'])
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
train, val, test = preprocess_movielens_1m()

num_items = ratings_df['MovieID'].nunique() # nog ff mooi maken met dat 2x inladen van de data
mask_token_id = num_items
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
train_dataset = BERT4RecDataset(train, num_items, mask_token_id)
val_dataset = BERT4RecDataset(val, num_items, mask_token_id)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=64)

model = BERT4Rec(num_items) 
train_bert4rec(model, train_loader, val_loader,device=device,num_epochs=1)