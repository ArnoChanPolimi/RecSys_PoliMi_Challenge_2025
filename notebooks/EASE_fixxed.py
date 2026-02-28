# notebooks/EASE_pipeline_fixed.py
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
    except ImportError:
        np.in1d = np.isin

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
from Evaluation.Evaluator import EvaluatorHoldout

# ==========================
# 0. 固定参数设置
# ==========================
BEST_PARAMS = {"l2_norm": 1420.85846932418286, "topK": 2734, "normalize_matrix": False}
CUTOFF = 20  # 比赛通常要求的推荐数量

# ==========================
# Logging configuration
# ==========================
log_dir = os.path.join(project_root, "log")
os.makedirs(log_dir, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(os.path.join(log_dir, "EASE_fixed_params.log")),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)

# ==========================
# 1. Load data
# ==========================
logger.info("===== 1. Loading data =====")
train_csv = "data/data_train.csv"
target_users_csv = "data/data_target_users_test.csv"

df_train = pd.read_csv(train_csv)
df_target_users = pd.read_csv(target_users_csv)

n_users = df_train["row"].max() + 1
n_items = df_train["col"].max() + 1
logger.info(f"Users: {n_users}, Items: {n_items}")

logger.info(BEST_PARAMS)

# ==========================
# 2. Split train/validation sets (用于本地验证)
# ==========================
logger.info("===== 2. Splitting train/validation sets for local validation =====")
# 使用简单的 mask 方式快速划分
train_rows, val_rows = [], []
for user_id, group in df_train.groupby("row"):
    if len(group) < 2:
        train_rows.extend(group.index)
        continue
    t_idx, v_idx = train_test_split(group.index, test_size=0.2, random_state=42)
    train_rows.extend(t_idx)
    val_rows.extend(v_idx)

URM_train = csr_matrix(
    (
        np.ones(len(train_rows)),
        (df_train.loc[train_rows, "row"], df_train.loc[train_rows, "col"]),
    ),
    shape=(n_users, n_items),
)
URM_val = csr_matrix(
    (
        np.ones(len(val_rows)),
        (df_train.loc[val_rows, "row"], df_train.loc[val_rows, "col"]),
    ),
    shape=(n_users, n_items),
)

# ==========================
# 3. Local Validation (使用固定参数测试)
# ==========================
logger.info("===== 3. Local Validation with fixed parameters =====")
evaluator_validation = EvaluatorHoldout(URM_val, cutoff_list=[20], exclude_seen=True)

recommender_val = EASE_R_Recommender(URM_train)
recommender_val.fit(**BEST_PARAMS)

results_dict, results_run_string = evaluator_validation.evaluateRecommender(
    recommender_val
)
logger.info(f"Local Validation Results:\n{results_run_string}")

# ==========================
# 4. Full Training (用全部数据训练最终模型)
# ==========================
logger.info("===== 4. Full training on URM_all =====")
URM_all = csr_matrix(
    (np.ones(len(df_train)), (df_train["row"], df_train["col"])),
    shape=(n_users, n_items),
)
final_model = EASE_R_Recommender(URM_all)
final_model.fit(**BEST_PARAMS)

# ==========================
# 5. Generate submission CSV
# ==========================
output_dir = os.path.join(project_root, "data", "output_data")
os.makedirs(output_dir, exist_ok=True)

timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
submission_filename = f"EASE_fixed_l2_{BEST_PARAMS['l2_norm']:.2f}_{timestamp}.csv"
submission_path = os.path.join(output_dir, submission_filename)

logger.info(f"===== 5. Generating submission: {submission_path} =====")
target_user_ids = df_target_users["user_id"].values
submission = []

for user_id in tqdm(target_user_ids, desc="Recommending"):
    # 根据比赛要求设定 cutoff，通常是 20
    recommended_items = final_model.recommend(user_id, cutoff=20)
    item_list_str = " ".join(map(str, recommended_items))
    submission.append([user_id, item_list_str])

submission_df = pd.DataFrame(submission, columns=["user_id", "item_list"])
submission_df.to_csv(submission_path, index=False)
logger.info("Process completed successfully!")
