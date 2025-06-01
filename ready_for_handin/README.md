# Recommender Systems Assignment 3, Group 1

## Overview
This project implements five different recommendation models, BERT4Rec, LightGCN, NCF, and SVD, three of which can be tuned, trained, and used to generate a submission file for a “next‐item” prediction task. The data includes user‐item interactions, item metadata, and a sample submission template.

## Instructions

### Dependencies
* Create and activate a virtual environment
* Clone this repository
* Install the required packages with ```pip install -r requirements.txt```


### HPO
* To perform hyperparameter optimization for a given model, run the hpo.py script inside that model’s folder. For example:
    - ```python lightgcn/hpo.py```
    - ```python svd/hpo.py```
* Each hpo.py will create a pickled study and save the best hyperparameters.
* After hpo finishes, you can visualize the search results by running ```python plot_hpo.py```

### Generate Submission File
* To train the final model on the full dataset and generate a submission file, run train.py inside the corresponding folder. For example:
    - ```python bert4rec/train.py```
    - ```python lightgcn/train.py```
* Each train.py will load data, train the model, and write out a submission CSV (named submission.csv for BERT4Rec, submission_lightgcn.csv for LightGCN, submission_ncf.csv for NCF, and submission_final_svd.csv for SVD).