import torch
import pandas as pd
import numpy as np
from src.model import LightGCN
from src.dataset import load_data

def generate_topk_csv(model_path, data_path, out_path, top_k=10):
    edge_index, n_users, n_items = load_data(data_path)
    model = LightGCN(n_users, n_items, embedding_dim=64, n_layers=3, edge_index=edge_index)
    model.load_state_dict(torch.load(model_path))
    model.cuda()
    model.eval()

    with torch.no_grad():
        user_emb, item_emb = model.forward()
        scores = torch.matmul(user_emb, item_emb.T)  # [n_users, n_items]
        topk = torch.topk(scores, k=top_k, dim=1).indices.cpu().numpy()

    rows = []
    for u in range(n_users):
        for rank, i in enumerate(topk[u]):
            rows.append((u, i - n_users, rank + 1))  # Shift back to original item ID range

    df = pd.DataFrame(rows, columns=["user_id", "item_id", "rank"])
    df.to_csv(out_path, index=False)
    print(f"Saved top-{top_k} recommendations to {out_path}")
