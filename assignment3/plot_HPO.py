import joblib
from optuna.visualization import plot_optimization_history, plot_param_importances, plot_slice, plot_parallel_coordinate

# Load the study
study = joblib.load("assignment3\studies\optuna_study_lightgcn.pkl")

# 1. Optimization History (Recall@10 over trials)
fig1 = plot_optimization_history(study)
fig1.show()