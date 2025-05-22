# evaluate.py
import torch
import numpy as np
import time

def recall_at_k(pred_list, true_set, K):
    """Fraction of true items that appear in the top-K list."""
    if len(true_set) == 0:
        return 0.0
    pred_k = set(pred_list[:K])
    return len(pred_k & true_set) / len(true_set)

def ndcg_at_k(pred_list, true_set, K):
    """Normalized Discounted Cumulative Gain at K."""
    dcg = 0.0
    for rank, item in enumerate(pred_list[:K], start=1):
        if item in true_set:
            dcg += 1.0 / np.log2(rank + 1)
    # ideal DCG: assume all |true_set| items are in the top positions
    ideal_dcg = sum(1.0 / np.log2(i + 1) for i in range(1, min(len(true_set), K) + 1))
    return dcg / ideal_dcg if ideal_dcg > 0 else 0.0

@torch.no_grad()
def evaluate(model, data, user_pos_train, user_pos_val,
             n_users, n_items, K=10, device='cpu',
             batch_size=1024):
    print(f"→ Starting evaluation: n_users={n_users}, n_items={n_items}, batch_size={batch_size}")
    t0 = time.time()

    # 1️⃣ Forward pass timing
    print("  ‣ Computing embeddings…")
    t1 = time.time()
    u_emb, i_emb = model(data.edge_index.to(device),
                         data.edge_weight.to(device))
    print(f"    embeddings ready in {time.time()-t1:.2f}s")

    u_emb = u_emb.cpu().numpy()
    i_emb = i_emb.cpu().numpy()

    recall_scores, ndcg_scores = [], []

    # 2️⃣ Batch loop timing
    for batch_idx, start in enumerate(range(0, n_users, batch_size)):
        end = min(start+batch_size, n_users)
        print(f"  ‣ Batch {batch_idx}: users {start}-{end} …", end="", flush=True)
        t_batch = time.time()

        # score computation
        scores = u_emb[start:end] @ i_emb.T

        # masking
        for idx, u in enumerate(range(start, end)):
            scores[idx, list(user_pos_train[u])] = -np.inf

        # ranking & metrics
        ranked = np.argsort(-scores, axis=1)
        for idx, u in enumerate(range(start, end)):
            gt = user_pos_val[u]
            recall_scores.append(recall_at_k(ranked[idx], gt, K))
            ndcg_scores  .append(ndcg_at_k  (ranked[idx], gt, K))

        print(f"done in {time.time()-t_batch:.2f}s")

    print(f"→ Finished evaluation in {time.time()-t0:.1f}s")

    return {
        f"recall@{K}": np.mean(recall_scores),
        f"ndcg@{K}":   np.mean(ndcg_scores),
    }
