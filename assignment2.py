import os
import zipfile
import urllib.request
import pandas as pd
from tqdm import tqdm
import math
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
            genre_ids = batch['genre_ids'].to(device)

            logits = model(input_ids, attention_mask, genre_ids)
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

def pad_or_truncate(seq, max_len=20, pad_val=0):
    if len(seq) >= max_len:
        return seq[-max_len:]
    else:
        return seq + [pad_val] * (max_len - len(seq)) 
    # return seq[-max_len:] if len(seq) >= max_len else seq + [pad_val] * (max_len - len(seq)) # dit is de originele maar ik vind hem minder duidelijk

def extract_genre_encodings(movies_df):
    # Split genre strings into lists
    genre_lists = movies_df['Genres'].str.split('|')
    
    # Build vocabulary
    unique_genres = sorted(set(g for sublist in genre_lists for g in sublist))
    genre_encoder = {genre: idx for idx, genre in enumerate(unique_genres)}

    # Convert movie genres to index lists
    movie2genre_ids = {
        movie_id: [genre_encoder[g] for g in genres if g in genre_encoder]
        for movie_id, genres in genre_lists.items()
    }

    return movie2genre_ids, genre_encoder

def preprocess_movielens_1m(data_dir='data', max_seq_len=20, seed=42):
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
    user_sequences = user_sequences.apply(lambda seq: pad_or_truncate(seq, max_seq_len))
    all_user_ids = user_sequences.index.tolist()
    np.random.seed(seed)
    np.random.shuffle(all_user_ids)

    RATIOS = {"train": 0.7, "val": 0.15, "test": 0.15}
    train_users, temp = train_test_split(all_user_ids, test_size=1 - RATIOS["train"], random_state=seed)
    val_users, test_users = train_test_split(temp, test_size=RATIOS["test"] / (RATIOS["test"] + RATIOS["val"]), random_state=seed)
    train = user_sequences.loc[train_users].reset_index().rename(columns={'UserID': 'user_id', 0: 'sequence', "MovieID": "sequence"})
    val = user_sequences.loc[val_users].reset_index().rename(columns={'UserID': 'user_id', 0: 'sequence', "MovieID": "sequence"})
    test = user_sequences.loc[test_users].reset_index().rename(columns={'UserID': 'user_id', 0: 'sequence', "MovieID": "sequence"})

    movie2genre_ids, genre_encoder = extract_genre_encodings(movies_df)
    return train, val, test, ratings_df['MovieID'].nunique(), movie2genre_ids, genre_encoder


# https://huggingface.co/docs/transformers/v4.51.3/en/model_doc/bert#transformers.BertModel
# versie klopt niet maar info wel accuraat
# ff kijken of al die requirments al in het BertModel zitten
# stuk sneller en geen performance bugs
class BERT4Rec(nn.Module):
    def __init__(self, num_items, len_genre_vocab, use_genres=True, hidden_size=256, num_layers=2, num_heads=4, max_seq_len=20, dropout=0.2):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.use_genres = use_genres
        config = BertConfig(
            vocab_size=num_items + 1,
            hidden_size=hidden_size,
            num_attention_heads=num_heads,
            num_hidden_layers=num_layers,
            max_position_embeddings=max_seq_len,
            hidden_dropout_prob=dropout,
            attention_probs_dropout_prob=dropout,
        )

        self.item_embedding = nn.Embedding(num_items + 1, hidden_size)
        if use_genres:
            self.genre_embedding = nn.Embedding(len_genre_vocab + 1, hidden_size) 

        self.bert = BertModel(config)
        self.output = nn.Linear(hidden_size, num_items)

    def forward(self, input_ids, attention_mask=None, genre_ids=None):
        item_embs = self.item_embedding(input_ids)  # [B, T, H]

        if self.use_genres and genre_ids is not None:
            genre_embs = self.genre_embedding(genre_ids)  # [B, T, G, H]
            genre_embs = genre_embs.mean(dim=2)          # [B, T, H]
            combined_embs = item_embs + genre_embs
        else:
            combined_embs = item_embs

        out = self.bert(inputs_embeds=combined_embs, attention_mask=attention_mask)
        logits = self.output(out.last_hidden_state)
        return logits
    

def mask_sequence(seq, mask_token_id, mask_prob=0.15):
    input_ids = list(seq)  # copy
    labels = [-100] * len(seq)  # initially, no labels to predict

    # Identify non-padding token indices
    valid_indices = [i for i, item in enumerate(seq) if item != 0]

    if len(valid_indices) == 0:
        # If the entire sequence is padding (unlikely but safe guard)
        return input_ids, labels

    # How many tokens to mask?
    num_to_mask = math.ceil(mask_prob * len(valid_indices))

    # Randomly choose indices to mask
    masked_indices = np.random.choice(valid_indices, size=num_to_mask, replace=False)

    for idx in masked_indices:
        labels[idx] = input_ids[idx]  # set label to the original token
        input_ids[idx] = mask_token_id  # replace input with MASK token

    return input_ids, labels

class BERT4RecDataset(Dataset):
    def __init__(self, df, num_items, movie2genre_ids, genre_encoder, max_genres=3, use_genres=True):
        self.df = df
        self.use_genres = use_genres
        self.num_items = num_items
        self.mask_token_id = num_items
        self.movie2genre_ids = movie2genre_ids
        self.genre_pad_id = len(genre_encoder)  # e.g., for padding
        self.max_genres = max_genres

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        seq = self.df.iloc[idx]['sequence']
        input_ids, labels = mask_sequence(seq, self.mask_token_id)
        attention_mask = [1 if token != 0 else 0 for token in input_ids]

        if self.use_genres:
            genre_ids = []
            for movie_id in seq:
                genres = self.movie2genre_ids.get(movie_id, [])
                padded_genres = genres[:self.max_genres] + [self.genre_pad_id] * (self.max_genres - len(genres))
                genre_ids.append(padded_genres)
        else:
            genre_ids = [[0] * self.max_genres for _ in seq]

        return {
            'input_ids': torch.tensor(input_ids),
            'labels': torch.tensor(labels),
            'attention_mask': torch.tensor(attention_mask),
            'genre_ids': torch.tensor(genre_ids)
        }


def train_bert4rec(model, train_loader, val_loader, num_epochs=10, lr=1e-4, patience=3, device='cuda'):
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    total_steps = len(train_loader) * num_epochs
    scheduler = get_scheduler("linear", optimizer=optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps)
    criterion = nn.CrossEntropyLoss(ignore_index=-100)

    best_ndcg = -float('inf')
    patience_counter = 0

    train_losses = []
    val_ndcgs = []
    val_recalls = []

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        for batch in train_loader:
            input_ids = batch['input_ids'].to(device)
            labels = batch['labels'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            genre_ids = batch['genre_ids'].to(device)

            outputs = model(input_ids, attention_mask, genre_ids)
            loss = criterion(outputs.view(-1, outputs.size(-1)), labels.view(-1))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        val_ndcg, val_recall = evaluate_ndcg_and_recall(model, val_loader, device)

        train_losses.append(avg_loss)
        val_ndcgs.append(val_ndcg)
        val_recalls.append(val_recall)

        print(f"Epoch {epoch + 1}, Train Loss: {avg_loss:.4f}")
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

    return train_losses, val_ndcgs, val_recalls


if __name__ == '__main__':
    config = {
        "NUM_RUNS": 3,
        "MASK_PROB": 0.15,
        "MAX_SEQ_LEN": 20,
        "BATCH_SIZE": 256,
        "NUM_EPOCHS": 50,
        "HIDDEN_LAYER_SIZE": 256,
        "NUM_LAYERS": 2,
        "DROPOUT": 0.1,
        "PATIENCE": 5,
        "LEARNING_RATE": 1e-3,
    }

    data_dir = 'data'
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train, val, test, num_items, movie2genre_ids, genre_encoder = preprocess_movielens_1m(data_dir, config["MAX_SEQ_LEN"])

    results = {True: {}, False: {}}

    for use_genres in [True, False]:
        print(f"\nRunning experiments with USE_GENRES = {use_genres}")
        
        train_dataset = BERT4RecDataset(train, num_items, movie2genre_ids, genre_encoder, use_genres=use_genres)
        val_dataset = BERT4RecDataset(val, num_items, movie2genre_ids, genre_encoder, use_genres=use_genres)
        test_dataset = BERT4RecDataset(test, num_items, movie2genre_ids, genre_encoder, use_genres=use_genres)

        train_loader = DataLoader(train_dataset, batch_size=config["BATCH_SIZE"], shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=config["BATCH_SIZE"])
        test_loader = DataLoader(test_dataset, batch_size=config["BATCH_SIZE"])

        all_train_losses = []
        all_val_ndcgs = []
        all_val_recalls = []
        all_test_ndcgs = []
        all_test_recalls = []

        for run in range(config["NUM_RUNS"]):
            print(f"Run {run+1}/{config['NUM_RUNS']}")

            model = BERT4Rec(
                num_items,
                hidden_size=config["HIDDEN_LAYER_SIZE"],
                num_layers=config["NUM_LAYERS"],
                dropout=config["DROPOUT"],
                use_genres=use_genres,
                len_genre_vocab=len(genre_encoder)
            )

            train_losses, val_ndcgs, val_recalls = train_bert4rec(
                model, train_loader, val_loader,
                device=device,
                num_epochs=config["NUM_EPOCHS"],
                lr=config["LEARNING_RATE"],
                patience=config["PATIENCE"]
            )

            # Reload best model for test evaluation
            model.load_state_dict(torch.load("best_model.pt"))
            test_ndcg, test_recall = evaluate_ndcg_and_recall(model, test_loader, device=device)

            all_train_losses.append(np.pad(train_losses, (0, config["NUM_EPOCHS"] - len(train_losses)), constant_values=np.nan))
            all_val_ndcgs.append(np.pad(val_ndcgs, (0, config["NUM_EPOCHS"] - len(val_ndcgs)), constant_values=np.nan))
            all_val_recalls.append(np.pad(val_recalls, (0, config["NUM_EPOCHS"] - len(val_recalls)), constant_values=np.nan))
            all_test_ndcgs.append(test_ndcg)
            all_test_recalls.append(test_recall)

        results[use_genres]["train_losses"] = np.array(all_train_losses)
        results[use_genres]["val_ndcgs"] = np.array(all_val_ndcgs)
        results[use_genres]["val_recalls"] = np.array(all_val_recalls)
        results[use_genres]["test_ndcgs"] = np.array(all_test_ndcgs)
        results[use_genres]["test_recalls"] = np.array(all_test_recalls)

    # ------- Plotting --------

    epochs = np.arange(1, config["NUM_EPOCHS"] + 1)

    def plot_loss(results):
        fig, ax = plt.subplots()
        for use_genres, color in zip([True, False], ['green', 'red']):
            mean = np.nanmean(results[use_genres]["train_losses"], axis=0)
            std = np.nanstd(results[use_genres]["train_losses"], axis=0)
            label = f"USE_GENRES={use_genres}"
            ax.plot(epochs, mean, label=label, color=color)
            ax.fill_between(epochs, mean - std, mean + std, alpha=0.3, color=color)
        ax.set_title('Training Loss')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.legend()
        ax.grid()
        plt.show()

    def plot_metrics(results):
        fig, ax = plt.subplots()
        for use_genres, color in zip([True, False], ['green', 'red']):
            mean_ndcg = np.nanmean(results[use_genres]["val_ndcgs"], axis=0)
            std_ndcg = np.nanstd(results[use_genres]["val_ndcgs"], axis=0)
            mean_recall = np.nanmean(results[use_genres]["val_recalls"], axis=0)
            std_recall = np.nanstd(results[use_genres]["val_recalls"], axis=0)
            label_ndcg = f"NDCG@10 USE_GENRES={use_genres}"
            label_recall = f"Recall@10 USE_GENRES={use_genres}"

            ax.plot(epochs, mean_ndcg, label=label_ndcg, linestyle='-')
            ax.fill_between(epochs, mean_ndcg - std_ndcg, mean_ndcg + std_ndcg, alpha=0.2)
            ax.plot(epochs, mean_recall, label=label_recall, linestyle='--')
            ax.fill_between(epochs, mean_recall - std_recall, mean_recall + std_recall, alpha=0.2)
        ax.set_title('Validation Metrics')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Score')
        ax.legend()
        ax.grid()
        plt.show()

    plot_loss(results)
    plot_metrics(results)

    # ------- Print Test Results --------
    print("\n=== Test Results ===")
    for use_genres in [True, False]:
        mean_ndcg = np.mean(results[use_genres]["test_ndcgs"])
        std_ndcg = np.std(results[use_genres]["test_ndcgs"])
        mean_recall = np.mean(results[use_genres]["test_recalls"])
        std_recall = np.std(results[use_genres]["test_recalls"])

        print(f"USE_GENRES={use_genres}")
        print(f"Test NDCG@10: {mean_ndcg:.4f} ± {std_ndcg:.4f}")
        print(f"Test Recall@10: {mean_recall:.4f} ± {std_recall:.4f}\n")


