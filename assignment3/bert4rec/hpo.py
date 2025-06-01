import os
import time
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import optuna
import joblib

from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder
from transformers import BertModel, BertConfig, get_scheduler
from tqdm import tqdm  # for progress bars
from torch.cuda.amp import autocast, GradScaler

# =============================================
# ========== Configuration Section ============
# =============================================
TRAIN_CSV  = "RS/assignment3/data/train.csv"
VAL_CSV    = "RS/assignment3/data/test.csv"  # validation file
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", DEVICE)

MAX_SEQ_LEN = 10    # fixed sequence length
MASK_PROB   = 0.15  # probability to mask each item during training
EPOCHS      = 10    # epochs per HPO trial

BEST_MODEL_PATH = "best_bert4rec_model.pt"
STUDY_PATH      = "optuna_study_bert4rec.pkl"

# =============================================
# ===== Hyperparameter Choice Lists (fixed) ===
# =============================================
HIDDEN_SIZE_CHOICES = [64, 128]
NUM_LAYERS_CHOICES  = [1, 2]
NUM_HEADS_CHOICES   = [1, 2]
DROPOUT_CHOICES     = [0.1, 0.2, 0.3]
BATCH_SIZE_CHOICES  = [64, 128, 256]

# =============================================
# ======== Utility / Preprocessing  ==========
# =============================================
def pad_or_truncate(seq, max_len=MAX_SEQ_LEN, pad_val=0):
    """
    If seq is longer than max_len, return only the last max_len.
    If shorter, pad on the left with pad_val until length = max_len.
    """
    if len(seq) >= max_len:
        return seq[-max_len:]
    else:
        return [pad_val] * (max_len - len(seq)) + seq


def build_preprocessed_dataframes(
    train_path: str,
    val_path: str,
    max_seq_len: int = MAX_SEQ_LEN
):
    """
    1) Read train.csv and answer.csv (only necessary columns).
    2) Fit LabelEncoders on union of all user_ids and item_ids.
    3) Build train_df: each row = (user_idx, sequence_list_of_length_max_seq_len).
       Build val_df: each row = (user_idx, sequence_list_of_length_max_seq_len)
       by splitting the comma-separated "item_id" in answer.csv.
    4) Return (train_df, val_df, n_users, n_items, user_encoder, item_encoder).

    Caches pickles to disk so that future runs skip the expensive grouping step.
    """
    # Paths to cache
    cache_dir = "RS/assignment3/bert4rec/_cache"
    os.makedirs(cache_dir, exist_ok=True)
    train_pickle = os.path.join(cache_dir, "train_sequences.pkl")
    val_pickle   = os.path.join(cache_dir, "val_sequences.pkl")
    encoders_pickle = os.path.join(cache_dir, "encoders.pkl")

    # If cached versions exist, load them:
    if os.path.exists(train_pickle) and os.path.exists(val_pickle) and os.path.exists(encoders_pickle):
        print("Loading preprocessed data from cache…")
        train_df = joblib.load(train_pickle)
        val_df   = joblib.load(val_pickle)
        user_encoder, item_encoder = joblib.load(encoders_pickle)
        n_users = len(user_encoder.classes_)
        n_items = len(item_encoder.classes_)
        return train_df, val_df, n_users, n_items, user_encoder, item_encoder

    # Otherwise, build from scratch:
    print("Reading raw CSVs and building encoders…")

    # Read CSVs with only needed columns (speeds things up)
    usecols_train = ["user_id", "item_id", "timestamp"]
    dtype_train = {
        "user_id": "category",
        "item_id": "category",
        "timestamp": "int64"
    }
    df_train_raw = pd.read_csv(
        train_path,
        usecols=usecols_train,
        dtype=dtype_train
    )

    usecols_val = ["user_id", "item_id"]  # here item_id is the 10-item string
    dtype_val = {
        "user_id": "category",
        "item_id": "string"
    }
    df_val_raw = pd.read_csv(
        val_path,
        usecols=usecols_val,
        dtype=dtype_val
    )

    # Build LabelEncoders on the union of user IDs and item IDs
    all_users = pd.concat([df_train_raw["user_id"], df_val_raw["user_id"]]).unique()

    train_items = df_train_raw["item_id"].astype(str)
    val_items_split = (
        df_val_raw["item_id"]
        .str.split(",", expand=True)
        .stack()
        .str.strip()
        .loc[lambda x: x != ""]
    )

    all_items = pd.concat([train_items, val_items_split]).unique()

    user_encoder = LabelEncoder().fit(all_users)
    item_encoder = LabelEncoder().fit(all_items)

    joblib.dump((user_encoder, item_encoder), encoders_pickle)

    n_users = len(user_encoder.classes_)
    n_items = len(item_encoder.classes_)
    print(f"Found {n_users} unique users, {n_items} unique items in union of train+val.")

    # ---- Encode train.csv into user_idx, item_idx ----
    df_train_raw["user_idx"] = user_encoder.transform(df_train_raw["user_id"])
    df_train_raw["item_idx"] = item_encoder.transform(df_train_raw["item_id"].astype(str))

    # Build training sequences by iterating over each user group with tqdm
    print("Grouping train.csv by user and padding/truncating sequences…")
    df_train_raw = df_train_raw.sort_values(by=["user_idx", "timestamp"])
    # Instead of groupby.apply, we explicitly loop so tqdm can show progress.
    grouped = df_train_raw.groupby("user_idx")["item_idx"]
    records = []  # will hold (user_idx, [padded/truncated sequence])
    for user_idx, item_series in tqdm(grouped, total=n_users, desc="Building train sequences"):
        seq = list(item_series)  # chronological list of item_idx
        seq = pad_or_truncate(seq, max_seq_len)
        records.append((user_idx, seq))

    train_df = pd.DataFrame(records, columns=["user_idx", "sequence"])
    joblib.dump(train_df, train_pickle)

    # Build validation sequences by iterating row-by-row with tqdm
    print("Parsing answer.csv item_id strings into label-encoded sequences…")
    df_val_raw["user_idx"] = user_encoder.transform(df_val_raw["user_id"])
    val_records = []  # will hold (user_idx, [padded/truncated sequence])
    for idx, row in tqdm(df_val_raw.iterrows(), total=len(df_val_raw), desc="Building val sequences"):
        user_idx = row["user_idx"]
        raw_str = row["item_id"]  # e.g. "355,32454,49884,…"
        parts = raw_str.split(",")
        parts = [x.strip() for x in parts if x.strip() != ""]
        encoded = []
        for rid in parts:
            try:
                eid = item_encoder.transform([rid])[0]
                encoded.append(eid)
            except ValueError:
                # If an item from answer.csv wasn't seen in train, skip it
                continue
        encoded = pad_or_truncate(encoded, max_seq_len)
        val_records.append((user_idx, encoded))

    val_df = pd.DataFrame(val_records, columns=["user_idx", "sequence"])
    joblib.dump(val_df, val_pickle)

    print("Finished preprocessing and cached results.")
    return train_df, val_df, n_users, n_items, user_encoder, item_encoder


# =============================================
# ========= Raw Sequence Dataset  =============
# =============================================
class BERT4RecRawDataset(Dataset):
    """
    Returns a raw [MAX_SEQ_LEN] LongTensor for each user’s sequence.
    Masking is applied in the collate_fn.
    """
    def __init__(self, df: pd.DataFrame):
        super().__init__()
        self.df = df  # expects columns ["user_idx", "sequence"]

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        seq = self.df.iloc[idx]["sequence"]  # a Python list length MAX_SEQ_LEN
        return torch.LongTensor(seq)        # return a [MAX_SEQ_LEN]-shaped Tensor


# =============================================
# ========= Collate Function  ================
# =============================================
def bert4rec_collate_fn(batch_seqs):
    """
    batch_seqs: list of [MAX_SEQ_LEN]-shaped LongTensors (raw sequences).
    Returns a dict with:
      - input_ids:      [B, T] where 15% of nonzero tokens are replaced by mask_token_id
      - labels:         [B, T] where true item_idx is at masked positions, else -100
      - attention_mask: [B, T] where 1 if token != 0 (non-pad), else 0
    """
    batch = torch.stack(batch_seqs, dim=0)  # [B, T]
    B, T = batch.shape

    nonpad_mask = (batch != 0)          # True where there is a real item
    rand_tensor = torch.rand(B, T)      # uniform [0,1)
    mask_positions = (rand_tensor < MASK_PROB) & nonpad_mask  # boolean mask

    global NUM_ITEMS
    mask_token_id = NUM_ITEMS  # treat index = n_items as their “[MASK]”

    input_ids = batch.clone()
    input_ids[mask_positions] = mask_token_id

    labels = torch.full_like(batch, fill_value=-100)  # [B, T]
    labels[mask_positions] = batch[mask_positions]     # original item_idx at masked positions

    attention_mask = (batch != 0).long()  # 1 where token != 0, else 0

    return {
        "input_ids":      input_ids,        # [B, T]
        "labels":         labels,          # [B, T]
        "attention_mask": attention_mask   # [B, T]
    }


# =============================================
# ============ BERT4Rec Model  ===============
# =============================================
class BERT4RecModel(nn.Module):
    def __init__(self, num_items, hidden_size, num_layers, num_heads, max_seq_len, dropout):
        super().__init__()
        self.num_items = num_items
        self.hidden_size = hidden_size
        self.max_seq_len = max_seq_len

        config = BertConfig(
            vocab_size = num_items + 1,        # 0..(n_items-1) = real items; index n_items = “[MASK]”
            hidden_size = hidden_size,
            num_attention_heads = num_heads,
            num_hidden_layers = num_layers,
            max_position_embeddings = max_seq_len,
            hidden_dropout_prob = dropout,
            attention_probs_dropout_prob = dropout,
        )

        self.item_embedding = nn.Embedding(num_items + 1, hidden_size, padding_idx=0)
        self.position_embedding = nn.Embedding(max_seq_len, hidden_size)
        self.bert = BertModel(config)
        self.output = nn.Linear(hidden_size, num_items)  # project to [0..n_items-1]

    def forward(self, input_ids, attention_mask):
        B, T = input_ids.size()
        device = input_ids.device

        item_embs = self.item_embedding(input_ids)            # [B, T, hidden]
        pos_ids = torch.arange(T, device=device).unsqueeze(0).expand(B, -1)
        pos_embs = self.position_embedding(pos_ids)           # [B, T, hidden]

        embeddings = item_embs + pos_embs                      # [B, T, hidden]
        outputs = self.bert(inputs_embeds=embeddings, attention_mask=attention_mask)
        seq_output = outputs.last_hidden_state                 # [B, T, hidden]

        logits = self.output(seq_output)                       # [B, T, n_items]
        return logits


# =============================================
# ======== Recall@K Evaluation Function ======
# =============================================
def evaluate_recall_at_k(model, dataloader, k=10, device="cpu"):
    """
    1) Forward pass to get logits: [B, T, n_items].
    2) For every position where label != -100, check if true label ∈ top-k.
    3) Return total_hits / total_masked_positions.
    """
    model.eval()
    total_hits = 0
    total_masked = 0

    with torch.no_grad():
        for batch in dataloader:
            input_ids      = batch["input_ids"].to(device)      # [B, T]
            attention_mask = batch["attention_mask"].to(device) # [B, T]
            labels         = batch["labels"].to(device)         # [B, T]

            with autocast():
                logits = model(input_ids, attention_mask)       # [B, T, n_items]

            mask_positions = (labels != -100)                   # [B, T]
            num_masked = mask_positions.sum().item()
            if num_masked == 0:
                continue

            topk = torch.topk(logits, k=k, dim=-1).indices      # [B, T, k]
            labels_expanded = labels.unsqueeze(-1)               # [B, T, 1]
            hits = (topk == labels_expanded).any(dim=-1)         # [B, T]

            hits_at_masked = hits & mask_positions               # [B, T]
            num_hits = hits_at_masked.sum().item()

            total_hits += num_hits
            total_masked += num_masked

    model.train()
    return (total_hits / total_masked) if total_masked > 0 else 0.0


# =============================================
# ============ Training Function =============
# =============================================
def train_one_epoch(model, dataloader, optimizer, scheduler, device="cpu"):
    """
    Train the model for one epoch. Returns average loss.
    Prunes the trial if an OOM occurs.
    """
    model.train()
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    scaler = GradScaler()

    pbar = tqdm(dataloader, desc="  Training batches", leave=False)
    for batch in pbar:
        input_ids      = batch["input_ids"].to(device)      # [B, T]
        attention_mask = batch["attention_mask"].to(device) # [B, T]
        labels         = batch["labels"].to(device)         # [B, T]

        optimizer.zero_grad()
        try:
            with autocast():
                logits = model(input_ids, attention_mask)    # [B, T, n_items]
                B, T, V = logits.size()

                loss = criterion(
                    logits.view(B * T, V),
                    labels.view(B * T)
                )

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if scheduler is not None:
                scheduler.step()

            total_loss += loss.item()
            pbar.set_postfix_str(f"loss={loss.item():.4f}")
        except RuntimeError as e:
            if "out of memory" in str(e):
                torch.cuda.empty_cache()
                raise optuna.exceptions.TrialPruned()
            else:
                raise

    avg_loss = total_loss / len(dataloader)
    return avg_loss


# =============================================
# ===== Objective Function for HPO ============
# =============================================
def objective(trial):
    global NUM_ITEMS

    # Sample hyperparameters
    hidden_size = trial.suggest_categorical("hidden_size", HIDDEN_SIZE_CHOICES)
    num_layers  = trial.suggest_categorical("num_layers", NUM_LAYERS_CHOICES)
    num_heads   = trial.suggest_categorical("num_heads", NUM_HEADS_CHOICES)
    dropout     = trial.suggest_categorical("dropout", DROPOUT_CHOICES)
    lr          = trial.suggest_float("lr", 1e-5, 1e-4, log=True)
    batch_size  = trial.suggest_categorical("batch_size", BATCH_SIZE_CHOICES)

    print(f"\n[Trial {trial.number}] hidden_size={hidden_size}, layers={num_layers}, "
          f"heads={num_heads}, dropout={dropout:.2f}, lr={lr:.2e}, batch_size={batch_size}")

    # Reuse the preloaded DataFrames from global scope
    train_df = train_df_global
    val_df   = val_df_global
    n_items  = n_items_global
    NUM_ITEMS = n_items  # so collate_fn knows mask_token_id

    # Normal usage:
    train_dataset = BERT4RecRawDataset(train_df)
    val_dataset   = BERT4RecRawDataset(val_df)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=8,
        pin_memory=True,
        collate_fn=bert4rec_collate_fn
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=8,
        pin_memory=True,
        collate_fn=bert4rec_collate_fn
    )

    print(f"  → Created train_loader ({len(train_loader.dataset)} seqs), val_loader ({len(val_loader.dataset)} seqs).")
    print("  → Starting epoch 1 …")

    # Build model + optimizer + scheduler
    model = BERT4RecModel(
        num_items = n_items,
        hidden_size = hidden_size,
        num_layers = num_layers,
        num_heads = num_heads,
        max_seq_len = MAX_SEQ_LEN,
        dropout = dropout
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    total_steps = EPOCHS * len(train_loader)
    scheduler = get_scheduler(
        name="linear",
        optimizer=optimizer,
        num_warmup_steps=0,
        num_training_steps=total_steps
    )

    # Training + validation loop
    best_val_recall = 0.0
    for epoch in range(1, EPOCHS + 1):
        print(f"  Epoch {epoch}/{EPOCHS}:")
        t0 = time.time()
        avg_loss = train_one_epoch(model, train_loader, optimizer, scheduler, device=DEVICE)
        print(f"    → Training loss: {avg_loss:.4f}  (took {time.time() - t0:.1f}s)")

        val_recall = evaluate_recall_at_k(model, val_loader, k=10, device=DEVICE)
        print(f"    → Validation Recall@10: {val_recall:.4f}")

        trial.report(val_recall, step=epoch)
        if trial.should_prune():
            print(f"    ↪ Trial {trial.number} pruned at epoch {epoch}")
            raise optuna.exceptions.TrialPruned()

        if val_recall > best_val_recall:
            best_val_recall = val_recall
            torch.save(model.state_dict(), BEST_MODEL_PATH)

    return best_val_recall


# =============================================
# ============= Main HPO Loop ================
# =============================================
def main():
    global train_df_global, val_df_global, n_items_global

    # Preload & preprocess once (with caching + tqdm progress bars)
    train_df_global, val_df_global, n_users_global, n_items_global, user_enc, item_enc = \
        build_preprocessed_dataframes(TRAIN_CSV, VAL_CSV)

    # Create or load the Optuna study
    if os.path.exists(STUDY_PATH):
        print("Loading existing Optuna study...")
        study = joblib.load(STUDY_PATH)
    else:
        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=42),
            pruner=optuna.pruners.MedianPruner(n_warmup_steps=1),
        )

    # Run the HPO
    try:
        study.optimize(objective, n_trials=20, show_progress_bar=True)
    except KeyboardInterrupt:
        print("\nInterrupted by user. Saving study so far…")

    print("\n===== HPO Completed =====")
    print(f"Total trials run: {len(study.trials)}")
    print(f"Best validation Recall@10: {study.best_value:.4f}")
    print("Best hyperparameters:")
    for key, val in study.best_params.items():
        print(f"  • {key}: {val}")

    print(f"\nBest model saved to: {BEST_MODEL_PATH}")
    joblib.dump(study, STUDY_PATH)
    print(f"Optuna study saved to: {STUDY_PATH}")

if __name__ == "__main__":
    main()
