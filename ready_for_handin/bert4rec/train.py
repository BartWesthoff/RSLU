# train_bert4rec.py

import os
import time
import joblib
import torch
import torch.nn as nn
import pandas as pd

from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder
from transformers import BertModel, BertConfig, get_scheduler
from tqdm import tqdm
from torch.cuda.amp import autocast, GradScaler

# =============================================
# ========== Configuration Section ============
# =============================================
# Paths to your data
TRAIN_CSV       = "data/train.csv"
VAL_CSV         = "data/test.csv"  # validation file

# Device selection
DEVICE          = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", DEVICE)

# Fixed sequence & masking settings
MAX_SEQ_LEN     = 10      # sequence length
MASK_PROB       = 0.15    # probability to mask an item
EPOCHS          = 3       # number of epochs for training

# Where to save the final model
FINAL_MODEL_PATH = "bert4rec_final_model.pt"

# Hyperparameters (you can tweak these or pass them in via argparse if you prefer)
HIDDEN_SIZE     = 128
NUM_LAYERS      = 2
NUM_HEADS       = 2
DROPOUT         = 0.1
LR              = 2e-5
BATCH_SIZE      = 128
WEIGHT_DECAY    = 1e-5

# For caching preprocessed data
CACHE_DIR       = "bert4rec/_cache"
os.makedirs(CACHE_DIR, exist_ok=True)
TRAIN_PICKLE    = os.path.join(CACHE_DIR, "train_sequences.pkl")
VAL_PICKLE      = os.path.join(CACHE_DIR, "val_sequences.pkl")
ENCODERS_PICKLE = os.path.join(CACHE_DIR, "encoders.pkl")


# =============================================
# ======= Utility / Preprocessing  ============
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
    1) Read train.csv and val.csv (only necessary columns).
    2) Fit LabelEncoders on union of all user_ids and item_ids.
    3) Build train_df: each row = (user_idx, sequence_list_of_length_max_seq_len).
       Build val_df similarly, splitting the comma-separated "item_id" strings.
    4) Cache pickles so future runs reuse the preprocessing.
    Returns: (train_df, val_df, n_users, n_items, user_encoder, item_encoder)
    """
    # If cached versions exist, load them
    if (
        os.path.exists(TRAIN_PICKLE)
        and os.path.exists(VAL_PICKLE)
        and os.path.exists(ENCODERS_PICKLE)
    ):
        print("Loading preprocessed data from cache…")
        train_df = joblib.load(TRAIN_PICKLE)
        val_df   = joblib.load(VAL_PICKLE)
        user_encoder, item_encoder = joblib.load(ENCODERS_PICKLE)
        n_users = len(user_encoder.classes_)
        n_items = len(item_encoder.classes_)
        return train_df, val_df, n_users, n_items, user_encoder, item_encoder

    # Otherwise, build from scratch
    print("Reading raw CSVs and building encoders…")

    # Read CSVs with only needed columns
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

    usecols_val = ["user_id", "item_id"]  # here item_id is a "10-item" comma string
    dtype_val = {
        "user_id": "category",
        "item_id": "string"
    }
    df_val_raw = pd.read_csv(
        val_path,
        usecols=usecols_val,
        dtype=dtype_val
    )

    # Build LabelEncoders on union of user IDs and item IDs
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

    joblib.dump((user_encoder, item_encoder), ENCODERS_PICKLE)

    n_users = len(user_encoder.classes_)
    n_items = len(item_encoder.classes_)
    print(f"Found {n_users} unique users, {n_items} unique items in union of train+val.")

    # ---- Encode train.csv into user_idx, item_idx ----
    df_train_raw["user_idx"] = user_encoder.transform(df_train_raw["user_id"])
    df_train_raw["item_idx"] = item_encoder.transform(df_train_raw["item_id"].astype(str))

    # Build training sequences (group by user, pad/truncate)
    print("Grouping train.csv by user and padding/truncating sequences…")
    df_train_raw = df_train_raw.sort_values(by=["user_idx", "timestamp"])
    grouped = df_train_raw.groupby("user_idx")["item_idx"]
    records = []
    for user_idx, item_series in tqdm(grouped, total=n_users, desc="Building train sequences"):
        seq = list(item_series)
        seq = pad_or_truncate(seq, max_len=max_seq_len)
        records.append((user_idx, seq))

    train_df = pd.DataFrame(records, columns=["user_idx", "sequence"])
    joblib.dump(train_df, TRAIN_PICKLE)

    # Build validation sequences (row-by-row: split comma string)
    print("Parsing val.csv item_id strings into label-encoded sequences…")
    df_val_raw["user_idx"] = user_encoder.transform(df_val_raw["user_id"])
    val_records = []
    for idx, row in tqdm(df_val_raw.iterrows(), total=len(df_val_raw), desc="Building val sequences"):
        user_idx = row["user_idx"]
        raw_str = row["item_id"]  # e.g., "355,32454,49884,…"
        parts = raw_str.split(",")
        parts = [x.strip() for x in parts if x.strip() != ""]
        encoded = []
        for rid in parts:
            try:
                eid = item_encoder.transform([rid])[0]
                encoded.append(eid)
            except ValueError:
                # If an item from val wasn't seen in train, skip it
                continue
        encoded = pad_or_truncate(encoded, max_len=max_seq_len)
        val_records.append((user_idx, encoded))

    val_df = pd.DataFrame(val_records, columns=["user_idx", "sequence"])
    joblib.dump(val_df, VAL_PICKLE)

    print("Finished preprocessing and cached results.")
    return train_df, val_df, n_users, n_items, user_encoder, item_encoder


# =============================================
# ===== Raw Sequence Dataset  ================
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
        return torch.LongTensor(seq)         # return a [MAX_SEQ_LEN]-shaped Tensor


# =============================================
# ========= Collate Function  =================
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

    nonpad_mask = (batch != 0)                # True where there is a real item
    rand_tensor = torch.rand(B, T)            # uniform [0,1)
    mask_positions = (rand_tensor < MASK_PROB) & nonpad_mask  # boolean mask

    global NUM_ITEMS
    mask_token_id = NUM_ITEMS  # treat index = n_items as “[MASK]”

    input_ids = batch.clone()
    input_ids[mask_positions] = mask_token_id

    labels = torch.full_like(batch, fill_value=-100)  # [B, T]
    labels[mask_positions] = batch[mask_positions]     # original item_idx at masked positions

    attention_mask = (batch != 0).long()               # 1 where token != 0, else 0

    return {
        "input_ids":      input_ids,        # [B, T]
        "labels":         labels,           # [B, T]
        "attention_mask": attention_mask    # [B, T]
    }


# =============================================
# ========== BERT4Rec Model  ==================
# =============================================
class BERT4RecModel(nn.Module):
    def __init__(self, num_items, hidden_size, num_layers, num_heads, max_seq_len, dropout):
        super().__init__()
        self.num_items    = num_items
        self.hidden_size  = hidden_size
        self.max_seq_len  = max_seq_len

        config = BertConfig(
            vocab_size = num_items + 1,        # 0..(n_items-1) = real items; index n_items = “[MASK]”
            hidden_size = hidden_size,
            num_attention_heads = num_heads,
            num_hidden_layers = num_layers,
            max_position_embeddings = max_seq_len,
            hidden_dropout_prob = dropout,
            attention_probs_dropout_prob = dropout,
        )

        self.item_embedding     = nn.Embedding(num_items + 1, hidden_size, padding_idx=0)
        self.position_embedding = nn.Embedding(max_seq_len, hidden_size)
        self.bert               = BertModel(config)
        self.output             = nn.Linear(hidden_size, num_items)  # project to [0..n_items-1]

    def forward(self, input_ids, attention_mask):
        B, T = input_ids.size()
        device = input_ids.device

        item_embs = self.item_embedding(input_ids)            # [B, T, hidden]
        pos_ids   = torch.arange(T, device=device).unsqueeze(0).expand(B, -1)
        pos_embs  = self.position_embedding(pos_ids)           # [B, T, hidden]

        embeddings = item_embs + pos_embs                       # [B, T, hidden]
        outputs    = self.bert(inputs_embeds=embeddings, attention_mask=attention_mask)
        seq_output = outputs.last_hidden_state                  # [B, T, hidden]

        logits = self.output(seq_output)                        # [B, T, n_items]
        return logits


# =============================================
# ===== Recall@K Evaluation Function  ========
# =============================================
def evaluate_recall_at_k(model, dataloader, k=10, device="cpu"):
    """
    1) Forward pass to get logits: [B, T, n_items].
    2) For every position where label != -100, check if true label ∈ top-k.
    3) Return total_hits / total_masked_positions.
    """
    model.eval()
    total_hits   = 0
    total_masked = 0

    with torch.no_grad():
        for batch in dataloader:
            input_ids      = batch["input_ids"].to(device)      # [B, T]
            attention_mask = batch["attention_mask"].to(device) # [B, T]
            labels         = batch["labels"].to(device)         # [B, T]

            with autocast():
                logits = model(input_ids, attention_mask)       # [B, T, n_items]

            mask_positions = (labels != -100)                   # [B, T]
            num_masked     = mask_positions.sum().item()
            if num_masked == 0:
                continue

            topk            = torch.topk(logits, k=k, dim=-1).indices  # [B, T, k]
            labels_expanded = labels.unsqueeze(-1)               # [B, T, 1]
            hits           = (topk == labels_expanded).any(dim=-1)  # [B, T]

            hits_at_masked = hits & mask_positions               # [B, T]
            num_hits       = hits_at_masked.sum().item()

            total_hits   += num_hits
            total_masked += num_masked

    model.train()
    return (total_hits / total_masked) if total_masked > 0 else 0.0


# =============================================
# ============ Training Function  =============
# =============================================
def train_one_epoch(model, dataloader, optimizer, scheduler, device="cpu"):
    """
    Train the model for one epoch. Returns average loss.
    """
    model.train()
    total_loss = 0.0
    criterion  = nn.CrossEntropyLoss(ignore_index=-100)
    scaler     = GradScaler()

    pbar = tqdm(dataloader, desc="  Training batches", leave=False)
    for batch in pbar:
        input_ids      = batch["input_ids"].to(device)      # [B, T]
        attention_mask = batch["attention_mask"].to(device) # [B, T]
        labels         = batch["labels"].to(device)         # [B, T]

        optimizer.zero_grad()
        with autocast():
            logits = model(input_ids, attention_mask)       # [B, T, n_items]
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

    avg_loss = total_loss / len(dataloader)
    return avg_loss


# =============================================
# ============= Main Training Loop ============
# =============================================
def main():
    global NUM_ITEMS

    # Preprocess (or load cached) data
    train_df, val_df, n_users, n_items, user_enc, item_enc = \
        build_preprocessed_dataframes(TRAIN_CSV, VAL_CSV)

    NUM_ITEMS = n_items  # so collate_fn knows mask_token_id

    # Create datasets & dataloaders
    train_dataset = BERT4RecRawDataset(train_df)
    val_dataset   = BERT4RecRawDataset(val_df)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        collate_fn=bert4rec_collate_fn
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        collate_fn=bert4rec_collate_fn
    )

    print(f"train_loader size: {len(train_loader.dataset)} sequences")
    print(f"val_loader size:   {len(val_loader.dataset)} sequences")

    # Build model + optimizer + scheduler
    model = BERT4RecModel(
        num_items   = n_items,
        hidden_size = HIDDEN_SIZE,
        num_layers  = NUM_LAYERS,
        num_heads   = NUM_HEADS,
        max_seq_len = MAX_SEQ_LEN,
        dropout    = DROPOUT
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    total_steps = EPOCHS * len(train_loader)
    scheduler   = get_scheduler(
        name="linear",
        optimizer=optimizer,
        num_warmup_steps=0,
        num_training_steps=total_steps
    )

    # Training + validation loop
    best_val_recall = 0.0
    for epoch in range(1, EPOCHS + 1):
        print(f"\n=== Epoch {epoch}/{EPOCHS} ===")
        t0 = time.time()
        avg_loss = train_one_epoch(model, train_loader, optimizer, scheduler, device=DEVICE)
        print(f"Training loss: {avg_loss:.4f}  (took {time.time() - t0:.1f}s)")

        val_recall = evaluate_recall_at_k(model, val_loader, k=10, device=DEVICE)
        print(f"Validation Recall@10: {val_recall:.4f}")

        # Save best model
        if val_recall > best_val_recall:
            best_val_recall = val_recall
            torch.save(model.state_dict(), FINAL_MODEL_PATH)
            print(f"New best model saved (Recall@10={val_recall:.4f})")

    print("\n===== Training Completed =====")
    print(f"Best Validation Recall@10: {best_val_recall:.4f}")
    print(f"Final model saved to: {FINAL_MODEL_PATH}")


if __name__ == "__main__":
    # Run the training process
    main()

    # Load the trained model for inference
    print("Loading final BERT4Rec model for inference")
    _, _, n_users, n_items, user_encoder, item_encoder = \
        build_preprocessed_dataframes(TRAIN_CSV, VAL_CSV)
    NUM_ITEMS = n_items

    model = BERT4RecModel(
        num_items   = n_items,
        hidden_size = HIDDEN_SIZE,
        num_layers  = NUM_LAYERS,
        num_heads   = NUM_HEADS,
        max_seq_len = MAX_SEQ_LEN,
        dropout     = DROPOUT
    ).to(DEVICE)
    model.load_state_dict(torch.load(FINAL_MODEL_PATH, map_location=DEVICE))
    model.eval()

    # Reconstruct each user's last MAX_SEQ_LEN interactions from train.csv
    print("Reconstructing user sequences from data/train.csv")
    train_raw = pd.read_csv(TRAIN_CSV, usecols=["user_id", "item_id", "timestamp"])
    train_raw = train_raw[
        train_raw["user_id"].isin(user_encoder.classes_) &
        train_raw["item_id"].isin(item_encoder.classes_)
    ].copy()
    train_raw["u_idx"] = user_encoder.transform(train_raw["user_id"])
    train_raw["i_idx"] = item_encoder.transform(train_raw["item_id"].astype(str))
    train_raw = train_raw.sort_values(["u_idx", "timestamp"])

    user2seq = {}
    for u_idx, grp in train_raw.groupby("u_idx"):
        seq = list(grp["i_idx"])
        if len(seq) >= MAX_SEQ_LEN:
            seq = seq[-MAX_SEQ_LEN:]
        else:
            seq = [0] * (MAX_SEQ_LEN - len(seq)) + seq
        user2seq[u_idx] = seq

    # Load sample_submission.csv and prepare inference users
    sample_sub = pd.read_csv("data/sample_submission.csv")
    submission_uids = sample_sub["user_id"].unique()
    known_users = [u for u in submission_uids if u in user_encoder.classes_]
    if len(known_users) < len(submission_uids):
        missing = set(submission_uids) - set(known_users)
        print("Warning: some users in sample_submission are not in training data:", missing)

    # Map encoders back to raw IDs
    idx2user = {idx: u for idx, u in enumerate(user_encoder.classes_)}
    idx2item = {idx: i for idx, i in enumerate(item_encoder.classes_)}

    # Generate top-10 recommendations for each known user
    print("Generating top-10 recommendations")
    results = {}
    for raw_uid in tqdm(known_users, desc="Predicting"):
        u_idx = user_encoder.transform([raw_uid])[0]
        seq = user2seq.get(u_idx, [0] * MAX_SEQ_LEN)
        input_ids = torch.LongTensor(seq).unsqueeze(0).to(DEVICE)
        mask_token_id = n_items
        input_ids[0, -1] = mask_token_id

        attention_mask = (input_ids != 0).long().to(DEVICE)

        with torch.no_grad():
            logits = model(input_ids, attention_mask)
            last_logits = logits[0, -1, :]
            topk_inds = torch.topk(last_logits, 10).indices.cpu().numpy()

        rec_items = [idx2item[i] for i in topk_inds]
        results[raw_uid] = rec_items

    # Format and save the submission file
    def format_predictions(pred_dict):
        rows = []
        for user_id, item_list in pred_dict.items():
            item_str = ",".join(map(str, item_list))
            rows.append({
                "ID": user_id,
                "user_id": user_id,
                "item_id": item_str
            })
        return pd.DataFrame(rows)

    submission_df = format_predictions(results)
    submission_df.to_csv("submission_bert4rec.csv", index=False)
    print("Final submission saved: submission_bert4rec.csv")

