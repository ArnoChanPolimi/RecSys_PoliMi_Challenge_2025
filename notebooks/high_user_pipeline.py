# high_user_pipeline.py
import sys
import os
import logging
import numpy as np
from collections import defaultdict
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import datetime
from skopt import gp_minimize
from skopt.space import Integer, Real
from skopt.utils import use_named_args

# from run_all_algorithms import URM_test

# ==========================
# Project root & path setup
# ==========================
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
sys.path.append(project_root)


# 导入推荐算法
from Recommenders.EASE_R.EASE_R_Recommender import EASE_R_Recommender
from Recommenders.MatrixFactorization.IALSRecommender import IALSRecommender
from Recommenders.SLIM.SLIMElasticNetRecommender import SLIMElasticNetRecommender
from Recommenders.KNN.ItemKNNCFRecommender import ItemKNNCFRecommender
from Recommenders.GraphBased.P3alphaRecommender import P3alphaRecommender
from HyperparameterTuning.SearchBayesianSkopt import SearchBayesianSkopt
from HyperparameterTuning.SearchAbstractClass import SearchInputRecommenderArgs
from skopt.space import Real, Integer
from Evaluation.Evaluator import EvaluatorHoldout


# ==========================
# Logging configuration
# ==========================
log_dir = os.path.join(project_root, "log", "Hybird")  # 在 log 下新建 Hybird 文件夹
os.makedirs(log_dir, exist_ok=True)
logging.basicConfig(
    filename=os.path.join(log_dir, "Hybrid_pipeline_02.log"),
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)
logger.info("\n============================ Start NEW ===========================")


# ==========================
# 1️⃣ 加载 High 用户原始数据
# ==========================
high_csv = "data/grouped/group_high.csv"
df_high = pd.read_csv(high_csv)
print(f"High user data loaded, shape={df_high.shape}")

# ==========================
# 2️⃣ 用户列表和统计
# ==========================
high_users = df_high["row"].unique()
n_high_users = len(high_users)
n_items = df_high["col"].max() + 1
print(f"Number of High users: {n_high_users}, Number of items: {n_items}")

# ==========================
# 3️⃣ 每个用户拆分训练/测试集 (80% / 20%)
# ==========================
train_idx, test_idx = [], []

for uid, user_data in df_high.groupby("row"):
    if len(user_data) < 2:
        train_idx.extend(user_data.index)
    else:
        train_rows, test_rows = train_test_split(
            user_data.index, test_size=0.2, random_state=42
        )
        train_idx.extend(train_rows)
        test_idx.extend(test_rows)

df_train_high = df_high.loc[train_idx].copy()
df_test_high = df_high.loc[test_idx].copy()

print(
    f"High users split done: "
    f"train {df_train_high.shape[0]} rows, "
    f"test {df_test_high.shape[0]} rows"
)

# ==========================
# 4️⃣ 构建 High 用户训练矩阵
# ==========================
# 为了避免全局稀疏化，行号映射到 0~n_high_users-1
user_id_map = {uid: idx for idx, uid in enumerate(high_users)}
df_train_high["row_mapped"] = df_train_high["row"].map(user_id_map)
df_test_high["row_mapped"] = df_test_high["row"].map(user_id_map)

URM_train_high = csr_matrix(
    (np.ones(len(df_train_high)), (df_train_high["row_mapped"], df_train_high["col"])),
    shape=(n_high_users, n_items),
)

print(f"URM_train_high shape: {URM_train_high.shape}")


# ==========================
# 1️⃣ 固定参数（High 用户）
# ==========================
group_models = ["EASE", "SLIM", "ItemKNN", "Graph"]

fixed_params = {
    "EASE": {"l2": 0.1, "topK": None},  # topK 对 EASE 可选
    "SLIM": {"topK": 300, "l1_ratio": 0.001},
    "ItemKNN": {"topK": 150, "shrink": 5},
    "Graph": {"topK": 300, "alpha": 0.7},
}

algo_weights = {
    "EASE": 0.339,
    "SLIM": 0.254,
    "ItemKNN": 0.203,
    "Graph": 0.203,
}

# ==========================
# 2️⃣ 构建训练集字典
# ==========================
user_train_items = df_train_high.groupby("row_mapped")["col"].apply(set).to_dict()
test_user_items = df_test_high.groupby("row_mapped")["col"].apply(set).to_dict()
user_ids = list(test_user_items.keys())

# ==========================
# 3️⃣ 初始化每个用户的累积分数
# ==========================
user_item_scores = {uid: defaultdict(float) for uid in user_ids}

# ==========================
# 4️⃣ 遍历每个算法生成候选 Top200 并加权（归一化 + 权重）
# ==========================
for algo_name in group_models:
    params = fixed_params[algo_name]
    weight = algo_weights.get(algo_name, 1.0)

    if weight <= 0.0:
        continue

    # 模型训练
    if algo_name == "EASE":
        model = EASE_R_Recommender(URM_train_high)
        model.fit(l2_norm=params.get("l2", 1.0))
    elif algo_name == "SLIM":
        model = SLIMElasticNetRecommender(URM_train_high)
        model.fit(topK=params.get("topK", 100), l1_ratio=params.get("l1_ratio", 0.01))
    elif algo_name == "ItemKNN":
        model = ItemKNNCFRecommender(URM_train_high)
        model.fit(topK=params.get("topK", 100), shrink=params.get("shrink", 10))
    elif algo_name == "Graph":
        model = P3alphaRecommender(URM_train_high)
        model.fit(topK=params.get("topK", 100), alpha=params.get("alpha", 0.5))

    # 为每个用户生成 Top200 候选
    for uid in user_ids:
        train_items = user_train_items.get(uid, set())
        top_items, scores = model.recommend(uid, cutoff=200, return_scores=True)

        # 转为 numpy
        # 转为 numpy 浮点数组
        scores = np.array(scores, dtype=float)

        # 过滤掉 NaN（理论上应该没有，但防止）
        scores = np.nan_to_num(scores, nan=0.0)

        if len(scores) > 0:
            s_min, s_max = scores.min(), scores.max()
            if np.isclose(s_max, s_min):
                scores[:] = 1.0  # 所有分数相等，设为 1
            else:
                scores = (scores - s_min) / (s_max - s_min)

        # 加权累加
        # 改成：
        for item, s in zip(top_items, scores):
            if item in train_items:
                continue
            # s 可能是数组，这里保证是 float
            s = float(np.sum(s))  # 或 np.mean(s) 都行
            user_item_scores[uid][item] += s * weight


# ==========================
# 5️⃣ 从累积分数中选出最终 Top20
# ==========================
pred_dict = {}
for uid, item_score_dict in user_item_scores.items():
    sorted_items = sorted(item_score_dict.items(), key=lambda x: x[1], reverse=True)
    pred_dict[uid] = [item for item, _ in sorted_items[:20]]

# ==========================
# 6️⃣ Recall@20 计算
# ==========================
recalls = []
for uid, true_items in test_user_items.items():
    recommended = set(pred_dict.get(uid, []))
    hits = len(recommended & true_items)
    recall = hits / len(true_items) if len(true_items) > 0 else 0
    recalls.append(recall)

mean_recall = np.mean(recalls)
print(f"High users: Recall@20 = {mean_recall:.4f}")
