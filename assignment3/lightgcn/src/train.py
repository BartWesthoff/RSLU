import torch
import torch.optim as optim
import numpy as np
import random
from src.model import LightGCN
from src.dataset import load_data, sample_batch

def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

def train():
    set_seed()

    interactions, n_users, n_items = load_data("data/interactions.csv")
    edge_index = torch.tensor(interactions, dtype=torch.long)  # shape: (2, num_edges)

    model = LightGCN(n_users, n_items, embedding_dim=64, n_layers=3, edge_index=edge_index)
    model.cuda()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    n_epochs = 100
    batch_size = 1024
    for epoch in range(n_epochs):
        model.train()
        total_loss = 0
        n_batches = len(interactions[0]) // batch_size

        for _ in range(n_batches):
            users, pos_items, neg_items = sample_batch(interactions, n_users, n_items, batch_size)
            users = torch.tensor(users).long().cuda()
            pos_items = torch.tensor(pos_items).long().cuda()
            neg_items = torch.tensor(neg_items).long().cuda()

            loss = model.bpr_loss(users, pos_items, neg_items, lambda_reg=1e-4)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / n_batches
        print(f"Epoch {epoch+1}/{n_epochs} | Loss: {avg_loss:.4f}")

    torch.save(model.state_dict(), "lightgcn_model.pt")
    print("Model saved to lightgcn_model.pt")

if __name__ == "__main__":
    train()
