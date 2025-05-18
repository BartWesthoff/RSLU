"""
Evaluate a trained LightGCN on the A3 **test** set.

Run:
    python evaluate_lightgcn_test.py
"""
import random
from collections import defaultdict

import numpy as np
import torch

from src.dataset import load_data
from src.model    import LightGCN
from evaluate     import evaluate, evaluate_batched


# --------------------------------------------------------------------------- #
# 1. Reproducibility helper
# --------------------------------------------------------------------------- #
def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


# --------------------------------------------------------------------------- #
# 2. Small utility: edge list  →  {user: {item,…}}
# --------------------------------------------------------------------------- #
def build_user_pos(edge_index: np.ndarray, n_users: int) -> dict[int, set[int]]:
    user_pos: dict[int, set[int]] = defaultdict(set)
    for u, i in zip(edge_index[0], edge_index[1]):
        user_pos[int(u)].add(int(i) - n_users)      # shift items back to 0-based
    return user_pos


# --------------------------------------------------------------------------- #
# 3. Main
# --------------------------------------------------------------------------- #
def main() -> None:
    set_seed()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using {device}")

    # -------- ➊ load TRAIN graph (needed for embeddings) -------------------- #
    edge_train, n_users, n_items, *_ = load_data("assignment3/data/train.csv")
    user_pos_train = build_user_pos(edge_train, n_users)

    # -------- ➋ load TEST edges (ground truth) ----------------------------- #
    edge_test, _, _, *_ = load_data("assignment3/data/test.csv")
    user_pos_test = build_user_pos(edge_test, n_users)

    # -------- ➌ rebuild model skeleton ------------------------------------- #
    edge_index_t = torch.tensor(edge_train, dtype=torch.long, device=device)

    # Positional arguments → no incorrect keyword names possible
    model = LightGCN(
        n_users,          # #users
        n_items,          # #items
        64,               # embedding_dim (must match training)
        3,                # n_layers      (must match training)
        edge_index=edge_index_t,
    ).to(device)

    # -------- ➍ load trained weights --------------------------------------- #
    ckpt_path = "assignment3\lightgcn\lightgcn_model.pt"          # or your full/path/to/file.pt
    ckpt      = torch.load(ckpt_path, map_location=device)

    # -----------------------------------------------------------------
    # rename old parameter names to the new ones expected by LightGCN
    # -----------------------------------------------------------------
    rename = {
        "user_embedding.weight":  "embedding_user.weight",
        "item_embedding.weight":  "embedding_item.weight",
    }
    for old_key, new_key in rename.items():
        if old_key in ckpt and new_key not in ckpt:
            ckpt[new_key] = ckpt.pop(old_key)

    # now load without errors
    model.load_state_dict(ckpt, strict=True)
    model.eval()

    # -------- ➎ evaluate ---------------------------------------------------- #
    print("Evaluating on test set …")
    with torch.no_grad():
        evaluate_batched(
            model,
            user_pos_train,
            user_pos_test,
            n_users,
            n_items,
            K=10,            # or 20 / 50 …
            batch_size=512,  # tweak if you still hit memory limits
            device=device,
        )


if __name__ == "__main__":
    main()
