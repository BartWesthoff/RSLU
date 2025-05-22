import os
import random
import torch

import torch.nn.functional as F
import pandas as pd
import numpy as np
from torch_geometric.data import Data
from torch_geometric.utils import degree
from collections import defaultdict
from model import LightGCN
from dataset import load_data, split_data, sample_batch
from evaluate import evaluate
import os
print("cwd =", os.getcwd())
print("listing cwd:", os.listdir(os.getcwd()))

# ========= Training ========= #
def bpr_loss(u_emb, pos_emb, neg_emb):
    pos_score = (u_emb * pos_emb).sum(dim=1)
    neg_score = (u_emb * neg_emb).sum(dim=1)
    return -F.logsigmoid(pos_score - neg_score).mean()


def train(CONFIG):
    df, edge_index, n_users, n_items, user2idx, item2idx = load_data(CONFIG['TRAIN_PATH'])
    # and _then_ split them:
    edge_index_train, user_pos_train, user_pos_val = split_data(
        CONFIG, edge_index, n_users, n_items
    )

    edge_index = torch.LongTensor(edge_index_train)
    deg = degree(edge_index[0], num_nodes=n_users + n_items)
    inv_sqrt = deg.pow(-0.5)
    inv_sqrt[torch.isinf(inv_sqrt)] = 0
    norm = inv_sqrt[edge_index[0]] * inv_sqrt[edge_index[1]]

    data = Data(
        num_nodes=n_users + n_items,
        edge_index=edge_index,
        edge_weight=norm
    ).to(CONFIG['DEVICE'])

    model = LightGCN(n_users, n_items, CONFIG['EMB_DIM'], CONFIG['N_LAYERS']).to(CONFIG['DEVICE'])
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG['LR'])

    for epoch in range(1, CONFIG['EPOCHS'] + 1):
        model.train()
        users, pos, neg = sample_batch(user_pos_train, n_users, n_items, CONFIG['BATCH_SIZE'])

        max_u = max(users)
        assert max_u < n_users, f"Got bad user index {max_u} (n_users={n_users})"

        u_emb, i_emb = model(data.edge_index, data.edge_weight)
        u_vec = u_emb[torch.LongTensor(users).to(CONFIG['DEVICE'])]
        p_vec = i_emb[torch.LongTensor(pos).to(CONFIG['DEVICE'])]
        n_vec = i_emb[torch.LongTensor(neg).to(CONFIG['DEVICE'])]

        
        optimizer.zero_grad()
        loss = bpr_loss(u_vec, p_vec, n_vec)
        loss.backward()        
        optimizer.step()

        model.eval()
        with torch.no_grad():
            metrics = evaluate(
                model,
                data,
                user_pos_train,
                user_pos_val,
                n_users,
                n_items,
                K=10,
                device=CONFIG['DEVICE'],
                batch_size=CONFIG['BATCH_SIZE']
            )
        print(f"Epoch {epoch} | val Recall@10 = {metrics['recall@10']:.4f} | val NDCG@10 = {metrics['ndcg@10']:.4f}")

    print("User emb stats:", model.user_embedding.weight.mean().item(), model.user_embedding.weight.std().item())
    print("Item emb stats:", model.item_embedding.weight.mean().item(), model.item_embedding.weight.std().item())


    os.makedirs(os.path.dirname(CONFIG['MODEL_PATH']), exist_ok=True)
    torch.save(model.state_dict(), CONFIG['MODEL_PATH'])
    print(f"Model saved to {CONFIG['MODEL_PATH']}")


if __name__ == "__main__":
    # ========= Configuration ========= #
    CONFIG = {
        'TRAIN_PATH': 'assignment3/data/train.csv',
        'MODEL_PATH': 'assignment3/lightgcn/lightgcn_model2.pt',
        'EMB_DIM': 64,
        'N_LAYERS': 3,
        'BATCH_SIZE': 8192,
        'EPOCHS': 100,
        'LR': 1e-3,
        'DEVICE': torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    }
    train(CONFIG)
