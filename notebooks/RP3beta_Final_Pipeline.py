# notebooks\RP3beta_Final_Pipeline.py

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RP3beta_Final_Pipeline.py
集成 RP3beta 算法、贝叶斯搜索、分层评估与后处理优化的完整生产脚本
"""

import sys, os, logging, datetime, gc, time
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# ==========================
# 1. 环境配置
# ==========================
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
sys.path.append(project_root)

from Recommenders.GraphBased.RP3betaRecommender import RP3betaRecommender
from HyperparameterTuning.SearchBayesianSkopt import SearchBayesianSkopt
from Evaluation.Evaluator import EvaluatorHoldout
from HyperparameterTuning.SearchAbstractClass import SearchInputRecommenderArgs
from skopt.space import Integer, Real, Categorical

# 日志配置
# 确保日志目录在 log/RP3beta
log_dir = os.path.join(project_root, "log", "RP3beta")
os.makedirs(log_dir, exist_ok=True)
timestamp = datetime.datetime.now().strftime("%m%d_%H%M")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(f"{log_dir}/RP3beta_opt_{timestamp}.log"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)

# ==========================
# 2. 数据加载与统计分析
# ==========================
logger.info("===== Step 1: Data Analysis =====")
df_train = pd.read_csv(os.path.join(project_root, "data/data_train.csv"))
n_users = df_train["row"].max() + 1
n_items = df_train["col"].max() + 1

# 用户/物品活跃度统计
user_activity = df_train.groupby("row").size()
item_popularity = df_train.groupby("col").size()
logger.info(
    f"Statistics: {n_users} Users, {n_items} Items, {len(df_train)} Interactions"
)
logger.info(
    f"User Activity: Median={user_activity.median()}, Mean={user_activity.mean():.2f}"
)

# 应用用户降权 (你的原创逻辑)
threshold_90 = np.percentile(user_activity.values, 90)
user_weights = np.ones(n_users)
heavy_users = user_activity[user_activity > threshold_90].index
user_weights[heavy_users] = 0.7
logger.info(
    f"Applied 0.7 weight to {len(heavy_users)} users (> {threshold_90} interactions)"
)

# ==========================
# 3. 划分验证集 (User-based Split)
# ==========================
logger.info("===== Step 2: User-based 80/20 Split =====")
train_indices, val_indices = [], []
for user_id, group in tqdm(df_train.groupby("row"), desc="Splitting"):
    indices = group.index.values
    if len(indices) >= 2:
        t_idx, v_idx = train_test_split(indices, test_size=0.2, random_state=42)
        train_indices.extend(t_idx)
        val_indices.extend(v_idx)
    else:
        train_indices.extend(indices)

URM_train = csr_matrix(
    (
        np.ones(len(train_indices))
        * user_weights[df_train.loc[train_indices, "row"].values],
        (df_train.loc[train_indices, "row"], df_train.loc[train_indices, "col"]),
    ),
    shape=(n_users, n_items),
)
URM_val = csr_matrix(
    (
        np.ones(len(val_indices)),
        (df_train.loc[val_indices, "row"], df_train.loc[val_indices, "col"]),
    ),
    shape=(n_users, n_items),
)
URM_all = csr_matrix(
    (
        np.ones(len(df_train)) * user_weights[df_train["row"].values],
        (df_train["row"], df_train["col"]),
    ),
    shape=(n_users, n_items),
)

# 评估器 (分层抽样 2000 个用户以平衡速度与准确度)
evaluator_val = EvaluatorHoldout(URM_val, cutoff_list=[20])

# ==========================
# 4. 贝叶斯自动化调参
# ==========================
logger.info("===== Step 3: Bayesian Search for Best Alpha/Beta =====")

# 根据 RP3beta 的特性定义搜索空间
hyperparameter_search_space = {
    "topK": Integer(8, 200),
    "alpha": Real(0.5, 12, prior="uniform"),
    "beta": Real(0.01, 1.9, prior="uniform"),  # 核心：控制热门项惩罚强度
    "normalize_similarity": Categorical([True]),
}

recommender_class = RP3betaRecommender
parameter_search = SearchBayesianSkopt(
    recommender_class, evaluator_validation=evaluator_val
)

recommender_input_args = SearchInputRecommenderArgs(
    CONSTRUCTOR_POSITIONAL_ARGS=[URM_train], FIT_POSITIONAL_ARGS=[], FIT_KEYWORD_ARGS={}
)

parameter_search.search(
    recommender_input_args=recommender_input_args,
    hyperparameter_search_space=hyperparameter_search_space,
    n_cases=30,
    n_random_starts=10,
    metric_to_optimize="RECALL",
    cutoff_to_optimize=20,
    output_folder_path="result_experiments/",
    output_file_name_root=recommender_class.RECOMMENDER_NAME,
    save_model="no",
)

# 获取最佳参数并展示
best_params = parameter_search.metadata_dict["hyperparameters_best"]

# 关键优化：强制转换类型，否则 np.argpartition 会崩
best_params["topK"] = int(best_params["topK"])
best_params["alpha"] = float(best_params["alpha"])
best_params["beta"] = float(best_params["beta"])

logger.info("-" * 50)
logger.info(f"BEST PARAMETERS FOUND: {best_params}")
logger.info("-" * 50)
# --- 修改结束 ---

# ==========================
# 5. 全量重训与后处理生成
# ==========================
logger.info("===== Step 4: Full Training & Submission =====")
final_model = RP3betaRecommender(URM_all)
final_model.fit(**best_params)

# 简单的后处理函数 (基于物品流行度的再平衡)
item_pop_array = np.array(URM_all.sum(axis=0)).flatten()


def get_processed_recommendations(user_id, cutoff=20):
    # 稍微多取一点候选集进行二次排序
    candidates = final_model.recommend(user_id, cutoff=cutoff + 10)
    if not candidates:
        return []
    # 你的逻辑：综合原始排序与流行度惩罚
    scores = []
    for i, item in enumerate(candidates):
        # 排名权重 + 流行度奖励 (1/log(pop))
        rank_score = 1.0 - (i / (cutoff + 10))
        pop_bonus = 0.2 * (1.0 / (np.log1p(item_pop_array[item]) + 1.0))
        scores.append(rank_score + pop_bonus)

    final_idx = np.argsort(-np.array(scores))
    return [candidates[i] for i in final_idx[:cutoff]]


# 生成最终文件
df_target = pd.read_csv(os.path.join(project_root, "data/data_target_users_test.csv"))
target_ids = df_target["user_id"].values
results = []

for uid in tqdm(target_ids, desc="Final Submission"):
    rec_list = get_processed_recommendations(uid)
    results.append(" ".join(map(str, rec_list)))

submission = pd.DataFrame({"user_id": target_ids, "item_list": results})
out_path = os.path.join(project_root, f"data/submission_RP3beta_opt_{timestamp}.csv")
submission.to_csv(out_path, index=False)
logger.info(f"Submission saved to: {out_path}")
