import pickle
from pathlib import Path

MAPPING_DIR = "assignment3/mappings"
Path(MAPPING_DIR).mkdir(parents=True, exist_ok=True)

def save_pickle(obj, path):
    with open(path, "wb") as f:
        pickle.dump(obj, f)

def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)

def create_or_load_mappings(train_df=None, is_eval=False):
    user_map_path = f"{MAPPING_DIR}/user2idx.pkl"
    item_map_path = f"{MAPPING_DIR}/item2idx.pkl"

    if is_eval:
        user2idx = load_pickle(user_map_path)
        item2idx = load_pickle(item_map_path)
    else:
        assert train_df is not None, "train_df must be provided in training mode."
        user2idx = {uid: idx for idx, uid in enumerate(sorted(train_df['user_id'].unique()))}
        item2idx = {iid: idx for idx, iid in enumerate(sorted(train_df['item_id'].unique()))}
        save_pickle(user2idx, user_map_path)
        save_pickle(item2idx, item_map_path)

    return user2idx, item2idx

def map_ids(df, user2idx, item2idx):
    df["user_idx"] = df["user_id"].map(user2idx)
    df["item_idx"] = df["item_id"].map(item2idx)

    # Drop rows with unseen users/items
    df.dropna(subset=["user_idx", "item_idx"], inplace=True)

    # Convert to int after dropping NaNs
    df["user_idx"] = df["user_idx"].astype(int)
    df["item_idx"] = df["item_idx"].astype(int)
    return df