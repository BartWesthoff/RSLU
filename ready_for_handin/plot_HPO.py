import optuna
import joblib
import matplotlib.pyplot as plt

# -------------------------
# 1. Load your three studies
# -------------------------
study1 = joblib.load("studies/optuna_study_als.pkl")
study2 = joblib.load("studies/optuna_study_svd.pkl")
study3 = joblib.load("studies/optuna_study_lightgcn.pkl")

# -------------------------
# 2. Define helper function
# -------------------------
def extract_history(study):
    """
    Returns (x_vals, y_vals, best_so_far) for only COMPLETED trials of `study`.
    """
    completed = [
        t for t in study.trials 
        if t.state == optuna.trial.TrialState.COMPLETE
    ]
    completed = sorted(completed, key=lambda t: t.number)
    
    x = [t.number for t in completed]
    y = [t.value  for t in completed]
    
    best = []
    current_max = -float("inf")
    for val in y:
        if val > current_max:
            current_max = val
        best.append(current_max)
    
    return x, y, best

# -------------------------
# 3. Extract histories
# -------------------------
x1, y1, best1 = extract_history(study1)
x2, y2, best2 = extract_history(study2)
x3, y3, best3 = extract_history(study3)

# -------------------------
# 4. Create subplots
# -------------------------
fig, axes = plt.subplots(
    nrows=1, ncols=3, 
    figsize=(18, 5), 
    sharey=False  # Change to True if you want a common y-axis
)

# List-ify for easy looping
studies = [(x1, y1, best1, "ALS"), 
           (x2, y2, best2, "SVD"), 
           (x3, y3, best3, "LightGCN")]

# -------------------------
# 5. Plot each study
# -------------------------
for ax, (x_vals, y_vals, best_so_far, title) in zip(axes, studies):
    # 5a. Scatter: each trial’s Recall@10
    ax.scatter(x_vals, y_vals, label="Trial value", alpha=0.6)
    
    # 5b. Line: best-so-far
    ax.plot(x_vals, best_so_far, 
            color="tab:red", 
            label="Best so far", 
            linewidth=2)
    
    # 5c. Aesthetic touches
    ax.set_title(title)
    ax.set_xlabel("Trial #")
    ax.set_ylabel("Recall@10")
    ax.legend(loc="lower right", fontsize="small")
    ax.grid(True, linestyle="--", alpha=0.4)

# Adjust layout so labels/titles don’t overlap
plt.tight_layout()
plt.show()
