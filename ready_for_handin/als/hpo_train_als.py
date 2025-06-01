
import numpy as np
import scipy.sparse as sparse
from implicit.als import AlternatingLeastSquares
import pandas as pd
df_train = pd.read_csv("data/train.csv")  
df_test = pd.read_csv("data/test.csv")
df = pd.concat([df_train, df_test], ignore_index=True)
user_ids = df["user_id"].unique()
item_ids = df["item_id"].unique()
user2idx = {uid: idx for idx, uid in enumerate(user_ids)}
item2idx = {iid: idx for idx, iid in enumerate(item_ids)}
df["user_idx"] = df["user_id"].map(user2idx)
df["item_idx"] = df["item_id"].map(item2idx)
conf_df = (
    df
    .groupby(["user_idx", "item_idx"])
    .size()
    .reset_index(name="confidence")
)
n_users = len(user_ids)
n_items = len(item_ids)
user_item_csr = sparse.csr_matrix(
    (conf_df["confidence"], (conf_df["user_idx"], conf_df["item_idx"])),
    shape=(n_users, n_items)
).tocsr()
alpha = 15
item_user_csr = (user_item_csr * alpha)
model = AlternatingLeastSquares(
    factors=32,
    regularization=0.0823464400153605,
    iterations=32,
    alpha=20
)
model.fit(item_user_csr)
df_sample_submission = pd.read_csv("data/sample_submission.csv")
users_to_predict = df_sample_submission['user_id']
df_submission = pd.DataFrame()
top_n = 10
for user_id in users_to_predict:
    if user_id not in user2idx:
        print(f"User {user_id} not found in training data.")
        continue
    try:
        items,scores = model.recommend(
            userid=user_id,
            user_items=user_item_csr[user_id],
            N=top_n
        )
        items = [item_ids[item] for item in items]
        items = ','.join(map(str, items))
        df_submission = pd.concat([
            df_submission,
            pd.DataFrame({
                'ID': user_id,
                'user_id': user_id,
                'item_id': [items]
            })]
        )
    except Exception as e:
        print(f"Error processing user {user_id}: {e}")
        continue
df_submission['item_id'] = df_submission['item_id'].apply(lambda x: [int(i) for i in str(x).split(',')])
def recall_at_k(df, df_test, k=10):
    total_recall = 0
    total_users = 0

    for user_id, group in df.groupby('user_id'):
        if user_id not in df_test['user_id'].values:
            continue
        total_users += 1
        items = group['item_id'].values[0]
        y = df_test[df_test['user_id'] == user_id]['item_id'].values[0]
        recall = len(set(items) & set(y)) / min(k, len(y))
        total_recall += recall

    return total_recall / total_users if total_users > 0 else 0
df_submission


df_submission['item_id'] = df_submission['item_id'].apply(lambda x: ','.join(map(str, x)))
df_submission.to_csv("submission_als.csv", index=False)
df_submission



import optuna
from implicit.als import AlternatingLeastSquares
import scipy.sparse as sparse
import numpy as np
import pandas as pd

df_train = pd.read_csv("data/train.csv")  
df_test = pd.read_csv("data/test.csv")
df = pd.concat([df_train, df_test], ignore_index=True)

user_ids = df["user_id"].unique()
item_ids = df["item_id"].unique()
user2idx = {uid: idx for idx, uid in enumerate(user_ids)}
item2idx = {iid: idx for idx, iid in enumerate(item_ids)}

df["user_idx"] = df["user_id"].map(user2idx)
df["item_idx"] = df["item_id"].map(item2idx)

conf_df = df.groupby(["user_idx", "item_idx"]).size().reset_index(name="confidence")

n_users = len(user_ids)
n_items = len(item_ids)

user_item_csr = sparse.csr_matrix(
    (conf_df["confidence"], (conf_df["user_idx"], conf_df["item_idx"])),
    shape=(n_users, n_items)
).tocsr()
users_to_predict = pd.read_csv("data/sample_submission.csv")['user_id']

def objective(trial):
    # Suggest hyperparameters
    factors = trial.suggest_categorical("factors", [16, 32, 64, 8])
    regularization = trial.suggest_float("regularization", 0.01, 0.2)
    iterations = trial.suggest_int("iterations", 10, 50)
    alpha = trial.suggest_categorical("alpha", [1, 3, 5, 10,15,20])

    model = AlternatingLeastSquares(
        factors=factors,
        regularization=regularization,
        iterations=iterations
    )

    item_user_csr = (user_item_csr * alpha).T.tocsr()  # implicit expects item-user
    model.fit(item_user_csr)

    # Inference
    df_submission = pd.DataFrame()
    top_n = 10
    for user_id in users_to_predict:
        if user_id not in user2idx:
            continue
        user_idx = user2idx[user_id]
        try:
            items, _ = model.recommend(
                userid=user_idx,
                user_items=user_item_csr[user_idx],
                N=top_n,
                filter_already_liked_items=False
            )
            items = [item_ids[i] for i in items]
            df_submission = pd.concat([
                df_submission,
                pd.DataFrame({
                    'ID': user_id,
                    'user_id': user_id,
                    'item_id': [items]
                })
            ])
        except Exception:
            continue
    if 'item_id' not in df_submission.columns:
        return 0.0
    df_submission['item_id'] = df_submission['item_id'].apply(lambda x: [int(i) for i in x])
    return recall_at_k(df_submission, df_test, k=10)

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=40)
print("Best parameters:", study.best_params)
print("Best recall@10:", study.best_value)
# save study as pickle file
import pickle
with open("study.pkl", "wb") as f:
    pickle.dump(study, f)