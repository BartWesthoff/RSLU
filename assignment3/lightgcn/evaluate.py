import torch
import os
import numpy as np
from collections import defaultdict
from tqdm import tqdm
from src.model import LightGCN
from src.dataset import load_data, split_data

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

def evaluate(model, user_pos_train, user_pos_val, n_users, n_items, top_k=10):
    model.eval()
    with torch.no_grad():
        user_emb, item_emb = model.forward()
        scores = torch.matmul(user_emb, item_emb.T)  # [n_users, n_items]
        scores = scores.cpu().numpy()

    # Exclude train positives from ranking
    for u in range(n_users):
        for i in user_pos_train[u]:
            scores[u][i] = -np.inf

    # Get top-k per user
    topk_indices = np.argpartition(scores, -top_k, axis=1)[:, -top_k:]
    topk_sorted = np.take_along_axis(scores, topk_indices, axis=1).argsort(axis=1)[:, ::-1]
    topk_items = np.take_along_axis(topk_indices, topk_sorted, axis=1)

    preds = {u: topk_items[u].tolist() for u in range(n_users)}
    recall = recall_at_k(preds, user_pos_val, k=top_k)
    print(f"Recall@{top_k}: {recall:.4f}")

# evaluate_batched.py  – use instead of your old evaluate()
import math
import numpy as np
import torch

def evaluate_batched(
    model,
    user_pos_train: dict[int, set[int]],
    user_pos_test : dict[int, set[int]],
    n_users: int,
    n_items: int,
    K: int = 10,
    batch_size: int = 512,
    device: torch.device | None = None,
):
    """
    Memory-friendly Recall@K / NDCG@K evaluation for LightGCN.
    Works entirely in torch tensors; no full (n_users × n_items) matrix.

    Returns
    -------
    recall : float
    ndcg   : float
    """
    if device is None:
        device = next(model.parameters()).device

    model.eval()
    with torch.no_grad():
        # Final user/item embeddings
        all_user_emb, all_item_emb = model.get_final_embeddings()  # (U,D), (I,D)
        all_user_emb = all_user_emb.to(device)
        all_item_emb = all_item_emb.to(device)

        recall_sum, ndcg_sum, n_eval_users = 0.0, 0.0, 0

        n_batches = math.ceil(n_users / batch_size)
        for idx in range(n_batches):
            u_start = idx * batch_size
            u_end   = min(u_start + batch_size, n_users)
            batch_users = torch.arange(u_start, u_end, device=device)

            # -------- 1. score this mini-batch --------
            user_vecs = all_user_emb[batch_users]            # (B,D)
            scores    = torch.matmul(user_vecs, all_item_emb.T)  # (B,I)

            # -------- 2. mask training positives in place --------
            for row, u in enumerate(batch_users.tolist()):
                if u in user_pos_train:
                    pos_items = torch.tensor(
                        list(user_pos_train[u]), device=device
                    )
                    scores[row, pos_items] = -1e9             # minus-inf

            # -------- 3. top-K & metrics --------
            topk_scores, topk_items = torch.topk(scores, K, dim=1)  # (B,K)

            for row, u in enumerate(batch_users.tolist()):
                test_items = user_pos_test.get(u, set())
                if not test_items:
                    continue  # skip users with no test interactions
                hits = torch.tensor(
                    [1 if i in test_items else 0 for i in topk_items[row].tolist()],
                    dtype=torch.float,
                    device=device,
                )

                n_rel = len(test_items)
                recall_sum += hits.sum().item() / min(K, n_rel)

                # DCG / IDCG
                if hits.sum() > 0:
                    rank = torch.arange(1, K + 1, device=device)
                    dcg  = (hits / torch.log2(rank + 1)).sum().item()
                    idcg = sum(1 / math.log2(r + 1) for r in range(1, min(n_rel, K) + 1))
                    ndcg_sum += dcg / idcg

                n_eval_users += 1

            # free the big `(B,I)` tensor ASAP
            del scores, topk_scores, topk_items

        recall = recall_sum / n_eval_users
        ndcg   = ndcg_sum   / n_eval_users
        print(f"Evaluated {n_eval_users} users | Recall@{K}: {recall:.4f} | NDCG@{K}: {ndcg:.4f}")
        return recall, ndcg

