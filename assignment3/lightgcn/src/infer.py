import pandas as pd
import numpy as np
import torch
import faiss
from torch_geometric.data import Data
from torch_geometric.utils import degree
from model import LightGCN  # adjust path as needed
import pickle
import os

# Set environment variable to avoid OpenMP error on some systems
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

print("Starting script...")

# Load mappings from when you trained your model
try:
    with open("assignment3/lightgcn/user2idx.pkl", "rb") as f:
        user2idx = pickle.load(f)
    with open("assignment3/lightgcn/item2idx.pkl", "rb") as f:
        item2idx = pickle.load(f)
    n_users, n_items = len(user2idx), len(item2idx)
    print(f"Loaded mappings. Number of users: {n_users}, Number of items: {n_items}")
except FileNotFoundError as e:
    print(f"Error loading mapping files: {e}. Make sure 'user2idx.pkl' and 'item2idx.pkl' are in 'assignment3/lightgcn/'.")
    exit()

# Load and merge train+test data
try:
    train = pd.read_csv("assignment3/data/train.csv")
    test = pd.read_csv("assignment3/data/test.csv")
    full = pd.concat([train, test], ignore_index=True)
    print(f"Loaded train and test data. Full dataset shape: {full.shape}")
except FileNotFoundError as e:
    print(f"Error loading data files: {e}. Make sure 'train.csv' and 'test.csv' are in 'assignment3/data/'.")
    exit()


full["uid"] = full["user_id"].map(user2idx)
full["iid"] = full["item_id"].map(item2idx)
print("Mapped user_id and item_id to uid and iid.")

# Drop unknown users/items (not seen in train)
initial_rows = len(full)
full = full.dropna(subset=["uid", "iid"])
rows_after_drop = len(full)
print(f"Dropped {initial_rows - rows_after_drop} rows with unknown users/items.")

full["uid"] = full["uid"].astype(int)
full["iid"] = full["iid"].astype(int)
print("Converted uid and iid to integer types.")

# Build edge_index for the graph
u = full["uid"].to_numpy()
v = full["iid"].to_numpy() + n_users
edge_index = np.vstack([np.concatenate([u, v]), np.concatenate([v, u])])
edge_index_tensor = torch.tensor(edge_index, dtype=torch.long)
print(f"Built edge_index tensor with shape: {edge_index_tensor.shape}")

# Calculate degrees and edge weights for LightGCN
deg = degree(edge_index_tensor[0], num_nodes=n_users + n_items)
inv_sqrt = deg.pow(-0.5)
inv_sqrt[torch.isinf(inv_sqrt)] = 0
edge_weight = inv_sqrt[edge_index_tensor[0]] * inv_sqrt[edge_index_tensor[1]]
data = Data(num_nodes=n_users + n_items, edge_index=edge_index_tensor, edge_weight=edge_weight)
print("Created PyTorch Geometric Data object.")

# Set device (CUDA if available, else CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
data = data.to(device)
print(f"Using device: {device}")

# Initialize and load LightGCN model
model = LightGCN(n_users, n_items, emb_dim=256, n_layers=3).to(device)
try:
    model.load_state_dict(torch.load("assignment3/lightgcn/lightgcn_model_train_test.pt", map_location=device))
    print("Loaded LightGCN model state dictionary.")
except FileNotFoundError as e:
    print(f"Error loading model file: {e}. Make sure 'lightgcn_model_train_test.pt' is in 'assignment3/lightgcn/'.")
    exit()

model.eval() # Set model to evaluation mode
print("Model set to evaluation mode.")

# Generate user and item embeddings
with torch.no_grad():
    u_emb, i_emb = model(data.edge_index, data.edge_weight)
    u_emb_np = u_emb.cpu().numpy().astype("float32")
    i_emb_np = i_emb.cpu().numpy().astype("float32")
    print(f"Generated user embeddings shape: {u_emb_np.shape}")
    print(f"Generated item embeddings shape: {i_emb_np.shape}")

# Initialize FAISS index
faiss_index = faiss.IndexFlatL2(u_emb_np.shape[1])
faiss_index.add(i_emb_np)
print(f"Initialized FAISS index with {faiss_index.ntotal} items.")

# Prepare for recommendation generation
user_ids = list(user2idx.keys())
user_indices = list(user2idx.values())
top_k = 10
print(f"Top-K recommendations to generate: {top_k}")

# Create a dictionary of seen items for each user
seen_dict = full.groupby("uid")["iid"].apply(set).to_dict()
inv_item2idx = {v: k for k, v in item2idx.items()}
submission = []
print("Starting recommendation generation for each user...")

# Generate recommendations
for i, (uid, idx) in enumerate(zip(user_ids, user_indices)):
    if i % 100 == 0: # Print progress every 100 users
        print(f"Processing user {i}/{len(user_ids)}")

    seen = seen_dict.get(idx, set())
    needed = top_k + len(seen) # Search for more items than needed to filter out seen
    user_vec = u_emb_np[idx:idx+1]
    _, idxs = faiss_index.search(user_vec, needed) # Perform FAISS search
    
    # Filter out seen items and take top_k
    recs = [i for i in idxs[0] if i not in seen][:top_k]
    item_ids = [inv_item2idx[i] for i in recs] # Convert back to original item_ids
    submission.append({"user_id": uid, "item_id": " ".join(map(str, item_ids))})

print("Finished generating recommendations for all users.")

# Create and save submission DataFrame
df_sub = pd.DataFrame(submission)
df_sub.to_csv("submission.csv", index=False)
print("Submission file 'submission.csv' created successfully.")
print("Script finished.")