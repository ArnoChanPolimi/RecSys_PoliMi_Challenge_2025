# notebooks\Top_Rank_Hybrid_Recommender.py
import sys
import os
import logging
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import datetime
from skopt import gp_minimize
from skopt.space import Integer, Real
from skopt.utils import use_named_args

# ==========================
# Project root & path setup
# ==========================
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
sys.path.append(project_root)


# 导入推荐算法
from Recommenders.EASE_R.EASE_R_Recommender import EASE_R_Recommender
from Recommenders.SLIM.SLIMElasticNetRecommender import SLIMElasticNetRecommender
from Recommenders.KNN.ItemKNNCFRecommender import ItemKNNCFRecommender
from Recommenders.GraphBased.P3alphaRecommender import P3alphaRecommender
from HyperparameterTuning.SearchBayesianSkopt import SearchBayesianSkopt
from HyperparameterTuning.SearchAbstractClass import SearchInputRecommenderArgs
from Recommenders.MatrixFactorization.IALSRecommender import IALSRecommender
from skopt.space import Real, Integer


# ==========================
# Logging configuration
# ==========================
log_dir = os.path.join(project_root, "log")
os.makedirs(log_dir, exist_ok=True)
logging.basicConfig(
    filename=os.path.join(log_dir, "Hybrid_pipeline.log"),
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
    logger.info(f"Training data loaded, shape={df_train.shape}")
except Exception as e:
    logger.exception(f"Failed to load training data: {e}")
    raise

try:
    df_target_users = pd.read_csv(target_users_csv)
    logger.info(f"Target users loaded, shape={df_target_users.shape}")
except Exception as e:
    logger.exception(f"Failed to load target users: {e}")
    raise

n_users = df_train["row"].max() + 1
n_items = df_train["col"].max() + 1
logger.info(f"Number of users: {n_users}, Number of items: {n_items}")

# ==========================
# 2. Build URM (sparse matrix)
# ==========================
logger.info("===== 2. Building URM =====")
URM_all = csr_matrix(
    (np.ones(len(df_train)), (df_train["row"], df_train["col"])),
    shape=(n_users, n_items),
)
logger.info(f"URM_all built, non-zero elements={URM_all.nnz}")

# ==========================
# 3. Split train/validation sets by user
# ==========================
logger.info("===== 3. Splitting train/validation sets =====")
train_rows, val_rows = [], []

for user_id, group in df_train.groupby("row"):
    n_user_interactions = len(group)
    if n_user_interactions < 2:
        train_rows.extend(group.index)
        continue
    train_idx, val_idx = train_test_split(group.index, test_size=0.2, random_state=42)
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
    f"Train/validation split done, train nnz={URM_train.nnz}, val nnz={URM_val.nnz}"
)

# ==========================
# 3b. User grouping by interactions
# ==========================
logger.info("===== 3b. User grouping based on actual data distribution =====")

# 修复：使用训练数据而不是所有数据来计算分组
user_interactions_train = np.array(URM_train.sum(axis=1)).ravel()  # ✅ 使用训练数据

# 分析数据分布
print("\n=== 用户交互分布分析 ===")
print(f"总用户数: {len(user_interactions_train)}")
print(f"最小交互数: {user_interactions_train.min()}")
print(f"最大交互数: {user_interactions_train.max()}")
print(f"平均交互数: {user_interactions_train.mean():.2f}")
print(f"中位数交互数: {np.median(user_interactions_train)}")

# 计算百分位数
percentiles = [25, 50, 75, 90, 95]
for p in percentiles:
    value = np.percentile(user_interactions_train, p)
    print(f"{p}% 分位数: {value:.1f}")

# 使用三分组：
low_thresh = np.percentile(user_interactions_train, 33)  # 33%分位
mid_thresh = np.percentile(user_interactions_train, 66)  # 66%分位

# 创建用户分组字典
user_group_dict = {}
for user_id, n_interactions in enumerate(user_interactions_train):
    if n_interactions <= low_thresh:
        user_group_dict[user_id] = "low"
    elif n_interactions <= mid_thresh:
        user_group_dict[user_id] = "mid"
    else:
        user_group_dict[user_id] = "high"


# ==========================
# 修改 create_group_urm 函数
# ==========================
def create_group_urm(URM_all, user_group_dict, group_name):
    """
    只为某一用户组创建局部 URM
    - 行数 = 该组用户数
    - 列数 = 全部 item
    - 不包含其他用户
    """
    group_users = [uid for uid, g in user_group_dict.items() if g == group_name]

    if len(group_users) == 0:
        raise ValueError(f"No users in group {group_name}")

    URM_group = URM_all[group_users, :].tocsr()
    return URM_group, group_users


# ==========================
# 修改 EvaluatorForGroup 类
# ==========================
class EvaluatorForGroup:
    def __init__(self, URM_val, user_group_dict, group_name, at=20):
        self.URM_val = URM_val
        self.user_group_dict = user_group_dict
        self.group_name = group_name
        self.cutoff = at

    def evaluateRecommender(self, recommender_object):
        group_scores = []

        # 获取该组的所有用户
        group_users = [
            uid for uid, g in self.user_group_dict.items() if g == self.group_name
        ]

        for user_id in group_users:
            relevant_items = self.URM_val[user_id].indices.tolist()
            if len(relevant_items) == 0:
                continue

            try:
                # 关键修改：使用 recommend 方法而不是 _compute_item_score
                recommended_items = recommender_object.recommend(
                    user_id=user_id, cutoff=self.cutoff
                )

                # 处理返回格式
                if recommended_items is None or len(recommended_items) == 0:
                    continue

                # 检查返回格式（可能是元组列表或整数列表）
                if isinstance(recommended_items[0], tuple):
                    # 如果是元组列表，提取第一个元素
                    recommended_items = [item for item, score in recommended_items]

                score = recall_at_k(recommended_items, relevant_items, k=self.cutoff)
                group_scores.append(score)

            except Exception as e:
                # 如果 recommend 方法失败，尝试备选方案
                logger.warning(f"为用户 {user_id} 生成推荐失败，尝试备选方案: {e}")

                try:
                    # 检查是否有 _compute_item_score 方法
                    if hasattr(recommender_object, "_compute_item_score"):
                        scores = recommender_object._compute_item_score([user_id])
                        if scores is not None and len(scores) > 0:
                            recommended_items = np.argsort(-scores[0])[: self.cutoff]
                            score = recall_at_k(
                                recommended_items, relevant_items, k=self.cutoff
                            )
                            group_scores.append(score)
                except Exception as e2:
                    logger.warning(f"备选方案也失败: {e2}")
                    continue

        return np.mean(group_scores) if group_scores else 0.0


# ==========================
# 修改推荐函数以处理可能的格式问题
# ==========================
def recommend_for_user_group(user_id, group, models_dict, weights_dict, at=20):
    item_score_dict = {}

    # 不同用户组，控制候选集大小
    if group == "high":
        candidate_size = 2000
    elif group == "mid":
        candidate_size = 1000
    else:
        candidate_size = 500

    for model_name, model in models_dict[group].items():
        weight = weights_dict[group].get(model_name, 0.0)
        if weight <= 0:
            continue

        try:
            recs = model.recommend(user_id, cutoff=candidate_size)

            if recs is None or len(recs) == 0:
                continue

            # 处理不同的返回格式
            for rank, rec in enumerate(recs):
                if isinstance(rec, tuple):
                    # 格式：(item_id, score)
                    item_id = rec[0]
                else:
                    # 格式：item_id
                    item_id = rec

                # 使用 rank-based score
                rank_score = 1.0 / (rank + 1)
                item_score_dict[item_id] = (
                    item_score_dict.get(item_id, 0.0) + weight * rank_score
                )

        except Exception as e:
            logger.warning(f"模型 {model_name} 为用户 {user_id} 推荐失败: {e}")
            continue

    if not item_score_dict:
        return []

    ranked_items = sorted(item_score_dict.items(), key=lambda x: x[1], reverse=True)
    return [item for item, _ in ranked_items[:at]]


# ==========================
# 4c. Define hyperparameter search space for each model
# ==========================

hyperparams_space = {
    "EASE": {"l2_norm": Real(1e-5, 1.0, prior="log-uniform")},
    "SLIM": {
        "topK": Integer(50, 500),
        "l1_ratio": Real(1e-5, 0.1, prior="log-uniform"),
    },
    "ItemKNN": {"topK": Integer(10, 200), "shrink": Integer(0, 100)},
    "Graph": {"alpha": Real(0.1, 1.0), "topK": Integer(50, 500)},
}


# Evaluator wrapper for SearchBayesianSkopt
class EvaluatorForGroup:
    def __init__(self, URM_val, user_group_dict, group_name, at=20):
        self.URM_val = URM_val
        self.user_group_dict = user_group_dict
        self.group_name = group_name
        self.cutoff = at

    def evaluateRecommender(self, recommender_object):
        group_scores = []
        for user_id, group in self.user_group_dict.items():
            if group != self.group_name:
                continue
            relevant_items = self.URM_val[user_id].indices.tolist()
            if len(relevant_items) == 0:
                continue
            scores = recommender_object._compute_item_score(user_id)  # 得到评分
            recommended_items = np.argsort(-scores.ravel())[: self.cutoff]

            score = recall_at_k(recommended_items, relevant_items, k=self.cutoff)
            group_scores.append(score)
        return np.mean(group_scores)


# ==========================
# 4d. Run Bayesian search for each model and user group
# ==========================


best_params_per_group = dict()

# 1️⃣ 贝叶斯搜索，保持不变
for group_name, model_names in user_group_models.items():
    logger.info(f"===== Optimizing group '{group_name}' =====")
    URM_group = create_group_urm(URM_train, user_group_dict, group_name)

    for model_name in model_names:
        logger.info(f"--- Optimizing model '{model_name}' ---")
        model_class = type(models[model_name])

        recommender_args = SearchInputRecommenderArgs(
            CONSTRUCTOR_POSITIONAL_ARGS=[],  # 如果模型构造器有位置参数就放这里
            CONSTRUCTOR_KEYWORD_ARGS={"URM_train": URM_group},  # 必须放在这里
        )

        optimizer = SearchBayesianSkopt(
            recommender_class=model_class,
            evaluator_validation=EvaluatorForGroup(
                URM_val, user_group_dict, group_name
            ),
            verbose=True,
        )

        optimizer.search(
            recommender_input_args=recommender_args,
            hyperparameter_search_space=hyperparams_space[model_name],
            metric_to_optimize="recall",
            cutoff_to_optimize=20,
            n_cases=25,
            n_random_starts=10,
            output_folder_path="hyperparam_search_results",
            output_file_name_root=f"{model_name}_{group_name}_bayes",
        )

        best_params = optimizer.best_configuration
        logger.info(f"Best params for {model_name} ({group_name}): {best_params}")
        best_params_per_group[(group_name, model_name)] = best_params

# 2️⃣ 用每个组的最优参数初始化模型（每组独立）
models_per_group = {}

for group_name, model_names in user_group_models.items():
    models_per_group[group_name] = {}
    for model_name in model_names:
        model_class = type(models[model_name])
        URM_group = create_group_urm(URM_train, user_group_dict, group_name)
        model_instance = model_class(URM_group)
        best_params = best_params_per_group[(group_name, model_name)]
        model_instance.fit(**best_params)
        models_per_group[group_name][model_name] = model_instance


# ==========================
# 5. Compute per-group model weights
# ==========================
logger.info("===== 5. Computing per-group model weights =====")

weights_per_group = dict()

for group_name, model_names in user_group_models.items():
    model_scores = []
    for model_name in model_names:
        # 获取模型实例
        model = models_per_group[group_name][model_name]

        # 在该组用户上计算 recall@20
        group_evaluator = EvaluatorForGroup(URM_val, user_group_dict, group_name)
        score = group_evaluator.evaluateRecommender(model)
        model_scores.append(score)

    # 归一化得权重
    total_score = sum(model_scores)
    if total_score > 0:
        weights = [s / total_score for s in model_scores]
    else:
        # 避免 total_score=0，平均分配
        weights = [1.0 / len(model_names)] * len(model_names)

    weights_per_group[group_name] = dict(zip(model_names, weights))
    logger.info(f"Group '{group_name}' model weights: {weights_per_group[group_name]}")


# ==========================
# 6. Evaluate recall@20 per user group
# ==========================


def evaluate_user_groups(URM_val, user_group_dict, at=20):
    """
    按用户组计算平均 recall@at
    URM_val: csr_matrix, 验证集
    user_group_dict: dict, user_id -> 'low'/'mid'/'high'
    """
    group_scores = {"low": [], "mid": [], "high": []}

    n_users = URM_val.shape[0]

    for user_id in range(n_users):
        group = user_group_dict.get(user_id, "low")
        # 获取验证集该用户真实交互
        relevant_items = URM_val[user_id].indices.tolist()
        if len(relevant_items) == 0:
            continue  # 没有验证数据就跳过

        # 获取推荐列表
        recommended_items = recommend_for_user_group(
            user_id, group, models_per_group, weights_per_group, at=at
        )
        score = recall_at_k(recommended_items, relevant_items, k=at)
        group_scores[group].append(score)

    # 计算每组平均 recall
    avg_scores = {g: np.mean(s) if len(s) > 0 else 0.0 for g, s in group_scores.items()}
    return avg_scores


logger.info("===== 6. Evaluating recall@20 per user group =====")
group_recall = evaluate_user_groups(URM_val, user_group_dict, at=20)
logger.info(f"Recall@20 per user group: {group_recall}")


# ==========================
# Generate recommendations for target users
# ==========================
logger.info("===== Generating submission =====")
output_dir = os.path.join(project_root, "data", "output_data")
os.makedirs(output_dir, exist_ok=True)

timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
submission_filename = f"submission_{timestamp}.csv"
submission_path = os.path.join(output_dir, submission_filename)

submission = []
for user_id in tqdm(df_target_users["user_id"].values):
    try:
        group = user_group_dict.get(user_id, "low")  # 默认 low
        recommended_items = recommend_for_user_group(
            user_id, group, models_per_group, weights_per_group, at=20
        )
        item_list_str = " ".join(map(str, recommended_items))
        submission.append([user_id, item_list_str])
    except Exception as e:
        logger.warning(f"Error generating recommendations for user {user_id}: {e}")
        submission.append([user_id, ""])


submission_df = pd.DataFrame(submission, columns=["user_id", "item_list"])
submission_df.to_csv(submission_path, index=False)
logger.info(f"Submission file generated at: {submission_path}")
