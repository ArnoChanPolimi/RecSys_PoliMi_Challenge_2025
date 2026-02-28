# notebooks/EASE_pipeline.py
import sys
import os
import logging
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import datetime

# ==========================
# Fix NumPy compatibility issues
# ==========================
if not hasattr(np, "in1d"):
    try:
        from numpy.lib.arraysetops import in1d

        np.in1d = in1d
        print(f"Imported in1d from numpy.lib.arraysetops")
    except ImportError:
        np.in1d = np.isin
        print(f"Using np.isin as replacement for np.in1d")

if not hasattr(np, "asscalar"):
    np.asscalar = lambda x: x.item()


# ==========================
# Set project root to Python path
# ==========================
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
sys.path.append(project_root)

# Import required modules
from Recommenders.EASE_R.EASE_R_Recommender import EASE_R_Recommender
from HyperparameterTuning.SearchBayesianSkopt import SearchBayesianSkopt
from Evaluation.Evaluator import EvaluatorHoldout
from HyperparameterTuning.SearchAbstractClass import SearchInputRecommenderArgs

# ==========================
# Logging configuration
# ==========================
algorithm_name = "EASE_LOO"
log_dir = os.path.join(project_root, "log", algorithm_name)
os.makedirs(log_dir, exist_ok=True)

logging.basicConfig(
    filename=os.path.join(log_dir, f"{algorithm_name}.log"),
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# ==========================
# 1. Load data
# ==========================
logger.info("===== 1. Loading data =====")
train_csv = "data/data_train.csv"
target_users_csv = "data/data_target_users_test.csv"

try:
    df_train = pd.read_csv(train_csv)
    logger.info(f"Training data loaded successfully, shape={df_train.shape}")
except Exception as e:
    logger.exception(f"Failed to load training data: {e}")
    raise

try:
    df_target_users = pd.read_csv(target_users_csv)
    logger.info(f"Target users data loaded successfully, shape={df_target_users.shape}")
except Exception as e:
    logger.exception(f"Failed to load target users data: {e}")
    raise

n_users = df_train["row"].max() + 1
n_items = df_train["col"].max() + 1
logger.info(f"Number of users: {n_users}, Number of items: {n_items}")

# ==========================
# 2. Build sparse matrix
# ==========================
logger.info("===== 2. Building sparse matrix URM_all =====")
URM_all = csr_matrix(
    (np.ones(len(df_train)), (df_train["row"], df_train["col"])),
    shape=(n_users, n_items),
)
logger.info(f"URM_all built successfully, non-zero elements={URM_all.nnz}")

# ==========================
# 3. Split train/validation sets (by user)
# ==========================
logger.info("===== 3. Splitting train/validation sets =====")
train_rows, val_rows = [], []

logger.info("===== 3. Leave-One-Out split =====")

train_rows = []
val_rows = []

rng = np.random.RandomState(42)

for user_id, group in df_train.groupby("row"):
    interactions = group.index.values

    # 只有 1 条交互的用户：全部进训练集（验证没法做）
    if len(interactions) < 2:
        train_rows.extend(interactions)
        continue

    # 随机选 1 个作为 validation
    val_idx = rng.choice(interactions, size=1, replace=False)
    train_idx = np.setdiff1d(interactions, val_idx)

    train_rows.extend(train_idx)
    val_rows.extend(val_idx)


df_train_split = df_train.loc[train_rows]
df_val_split = df_train.loc[val_rows]

URM_train = csr_matrix(
    (np.ones(len(df_train_split)), (df_train_split["row"], df_train_split["col"])),
    shape=(n_users, n_items),
)
URM_val = csr_matrix(
    (np.ones(len(df_val_split)), (df_val_split["row"], df_val_split["col"])),
    shape=(n_users, n_items),
)
logger.info(
    f"Train/validation split completed, train={URM_train.nnz}, validation={URM_val.nnz}"
)

# ==========================
# 4. Setup evaluator - optimized (evaluate only random users)
# ==========================
logger.info("===== 4. Setting up evaluator =====")

cutoff_list = [20]

# Set sample size (5000 is a balanced value for speed and accuracy)
SAMPLE_SIZE = 5000

# Find users with validation interactions
val_users_with_interactions = np.where(URM_val.sum(axis=1).A1 > 0)[0]
total_users_with_interactions = len(val_users_with_interactions)
logger.info(
    f"Total users with interactions in validation set: {total_users_with_interactions}"
)

if total_users_with_interactions > SAMPLE_SIZE:
    # Random sampling
    np.random.seed(42)
    sampled_users = np.random.choice(
        val_users_with_interactions, size=SAMPLE_SIZE, replace=False
    )

    # Create ignore_users list (ignore all users except sampled ones)
    all_users = np.arange(URM_val.shape[0])
    ignore_users = np.setdiff1d(all_users, sampled_users)

    logger.info(f"Randomly sampled {SAMPLE_SIZE} users for evaluation")

    evaluator_validation = EvaluatorHoldout(
        URM_val,
        cutoff_list=cutoff_list,
        exclude_seen=True,
        ignore_users=ignore_users.tolist(),
        verbose=False,
    )
else:
    logger.info(
        f"Evaluating all {total_users_with_interactions} users with interactions"
    )
    evaluator_validation = EvaluatorHoldout(
        URM_val, cutoff_list=cutoff_list, exclude_seen=True, verbose=False
    )

logger.info("Using system EvaluatorHoldout for validation set evaluation")

# ==========================
# 5. Bayesian search for best parameters
# ==========================
logger.info("===== 5. Bayesian search for best parameters =====")
from skopt.space import Integer, Real, Categorical

# Define hyperparameter search space for EASE
hyperparameter_search_space = {
    "l2_norm": Real(100, 2000, prior="log-uniform"),
    "topK": Integer(600, 5000),
    "normalize_matrix": Categorical([False, True]),
}


# Use Bayesian search with evaluator
bayes_search = SearchBayesianSkopt(
    EASE_R_Recommender,
    evaluator_validation=evaluator_validation,
    verbose=True,
)

logger.info("Starting Bayesian search...")

# EASE_R_Recommender fit parameters
recommender_input_args = SearchInputRecommenderArgs(
    CONSTRUCTOR_POSITIONAL_ARGS=[URM_train],
    CONSTRUCTOR_KEYWORD_ARGS={},
    FIT_POSITIONAL_ARGS=[],
    FIT_KEYWORD_ARGS={},
)

# Create temp output directory
tmp_output_dir = "tmp/log"
os.makedirs(tmp_output_dir, exist_ok=True)

# Call Bayesian search
bayes_search.search(
    recommender_input_args=recommender_input_args,
    hyperparameter_search_space=hyperparameter_search_space,
    metric_to_optimize="RECALL",
    cutoff_to_optimize=20,
    n_cases=10,
    n_random_starts=3,
    output_folder_path=tmp_output_dir + os.sep,
    output_file_name_root="EASE_BayesSearch",
    save_model="no",
    save_metadata=False,
)

# Safely get best parameters
try:
    if (
        hasattr(bayes_search, "metadata_dict")
        and bayes_search.metadata_dict
        and "hyperparameters_best" in bayes_search.metadata_dict
    ):
        best_params = bayes_search.metadata_dict["hyperparameters_best"]
        logger.info(f"Bayesian search completed, best parameters: {best_params}")

        # Get Recall@20 for best parameters
        best_result = bayes_search.metadata_dict.get("result_on_validation_best", {})
        if isinstance(best_result, dict) and 20 in best_result:
            best_recall_20 = best_result[20].get("RECALL", 0)
        elif isinstance(best_result, dict) and "RECALL" in best_result:
            best_recall_20 = best_result["RECALL"]
        else:
            best_recall_20 = 0

        logger.info(
            f"[BAYES BEST] l2_norm={best_params.get('l2_norm', 1000)}, "
            f"topK={best_params.get('topK', 500)}, "
            f"normalize_matrix={best_params.get('normalize_matrix', False)} | "
            f"Recall@20 = {best_recall_20:.6f}"
        )

    else:
        logger.warning("No valid parameters found in Bayesian search, using defaults")
        best_params = {"l2_norm": 1000, "topK": 500, "normalize_matrix": False}
except Exception as e:
    logger.warning(f"Error getting best parameters: {e}, using defaults")
    best_params = {"l2_norm": 1000, "topK": 500, "normalize_matrix": False}

# ==========================
# 6. Full training
# ==========================
logger.info("===== 6. Full training =====")
URM_full = URM_train + URM_val
try:
    final_model = EASE_R_Recommender(URM_full, verbose=True)

    final_model.fit(
        l2_norm=best_params.get("l2_norm", 1000),
        topK=best_params.get("topK", 500),
        normalize_matrix=best_params.get("normalize_matrix", False),
    )
    logger.info(f"Full training completed")
except Exception as e:
    logger.exception(f"Full training error: {e}")
    raise

# ==========================
# 7. Generate submission CSV
# ==========================
output_dir = os.path.join(project_root, "data", "output_data")
os.makedirs(output_dir, exist_ok=True)

algorithm_name = "EASE_LOO"

timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
submission_filename = (
    f"{algorithm_name}_l2_{best_params.get('l2_norm', 1000):.0f}_"
    f"topK_{best_params.get('topK', 500)}_"
    f"norm_{best_params.get('normalize_matrix', False)}_{timestamp}.csv"
)
submission_path = os.path.join(output_dir, submission_filename)


logger.info(f"===== 7. Generating submission CSV, path: {submission_path} =====")
submission = []

for user_id in tqdm(df_target_users["user_id"].values):
    try:
        # Use cutoff parameter
        recommended_items = final_model.recommend(user_id, cutoff=20)
        item_list_str = " ".join(map(str, recommended_items))
        submission.append([user_id, item_list_str])
    except Exception as e:
        logger.warning(f"Error generating recommendations for user {user_id}: {e}")
        submission.append([user_id, ""])

submission_df = pd.DataFrame(submission, columns=["user_id", "item_list"])
submission_df.to_csv(submission_path, index=False)
logger.info(f"{submission_filename} generated successfully!")
