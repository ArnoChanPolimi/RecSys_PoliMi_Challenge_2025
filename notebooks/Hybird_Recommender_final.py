# Hybird_Recommender_final.py
# ==========================
# Hybrid Recommender Final
# ==========================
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
# 2. Assign users to groups based on interaction count
# ==========================
user_interactions = df_train.groupby("row").size()
# 3 类划分（算法驱动）
groups_dict = {"low": [], "mid": [], "high": []}

for uid, count in user_interactions.items():
    if count <= 50:
        groups_dict["low"].append(uid)  # 稀疏用户
    elif count <= 200:
        groups_dict["mid"].append(uid)  # 中等用户
    else:
        groups_dict["high"].append(uid)  # 高活跃用户

# 输出每组用户数量，方便检查
for group_name, user_ids in groups_dict.items():
    print(f"Group '{group_name}': {len(user_ids)} users")


# 5. 输出每组 CSV
output_dir = "data/grouped"
os.makedirs(output_dir, exist_ok=True)

for group_name, user_ids in groups_dict.items():
    df_group = df_train[df_train["row"].isin(user_ids)].copy()
    output_path = os.path.join(output_dir, f"group_{group_name}.csv")
    df_group.to_csv(output_path, index=False)
    print(f"Group '{group_name}' saved, shape={df_group.shape} -> {output_path}")


# ==========================
# 6. Per-group train/test split (80%/20%) — 内存中
# ==========================
# 存储每组训练集和测试集 DataFrame
group_splits = {}

for group_name, user_ids in groups_dict.items():
    # 获取该组所有用户的交互
    df_group = df_train[df_train["row"].isin(user_ids)].copy()

    train_idx, test_idx = [], []

    # 对每个用户单独拆分
    for uid, user_data in df_group.groupby("row"):
        if len(user_data) < 2:
            # 交互过少的用户全部放训练集
            train_idx.extend(user_data.index)
        else:
            train_rows, test_rows = train_test_split(
                user_data.index, test_size=0.2, random_state=42
            )
            train_idx.extend(train_rows)
            test_idx.extend(test_rows)

    # 构建训练集和测试集 DataFrame
    df_train_group = df_group.loc[train_idx]
    df_test_group = df_group.loc[test_idx]

    # 存入字典，供后续模型训练使用
    group_splits[group_name] = {"train": df_train_group, "test": df_test_group}

    print(
        f"Group '{group_name}' split done: "
        f"train {df_train_group.shape[0]} rows, "
        f"test {df_test_group.shape[0]} rows"
    )

# ==========================
# 7. 每组固定算法和参数设置
# ==========================
group_models = {
    "low": ["EASE", "ItemKNN", "Graph"],
    "mid": ["EASE", "SLIM", "ItemKNN", "Graph"],
    "high": ["EASE", "SLIM", "ItemKNN", "Graph"],
}

fixed_params = {
    "low": {
        "EASE": {"l2": 0.5, "topK": 100},  # l2 正则化 + 预测前 100 个
        "SLIM": {"topK": 100, "l1_ratio": 0.01},
        "ItemKNN": {"topK": 50, "shrink": 20},
        "Graph": {"alpha": 0.5, "topK": 100},
    },
    "mid": {
        "EASE": {"l2": 0.3, "topK": 200},
        "SLIM": {"topK": 200, "l1_ratio": 0.01},
        "ItemKNN": {"topK": 100, "shrink": 10},
        "Graph": {"alpha": 0.6, "topK": 200},
    },
    "high": {
        "EASE": {"l2": 0.1, "topK": 200},
        "SLIM": {"topK": 300, "l1_ratio": 0.001},
        "ItemKNN": {"topK": 150, "shrink": 5},
        "Graph": {"alpha": 0.7, "topK": 300},
    },
}


logger.info("Fixed algorithms and parameters defined for each group.")

# ==========================
#  每组固定算法权重设置
# ==========================
algo_weights = {
    "low": {
        "EASE": 1.0,
        "SLIM": 0.0,  # low 用户 SLIM不启用
        "ItemKNN": 0.8,
        "Graph": 0.6,
    },
    "mid": {
        "EASE": 1.0,
        "SLIM": 0.8,
        "ItemKNN": 0.7,
        "Graph": 0.6,
    },
    "high": {
        "EASE": 0.9,
        "SLIM": 1.0,
        "ItemKNN": 0.6,
        "Graph": 0.7,
    },
}


# recall@20计算函数
def recall_at_20_group(pred_dict, df_test_group):
    """
    计算一个用户组的平均 Recall@20

    参数:
        pred_dict: dict, key=user_id, value=list，推荐的Top20物品
        df_test_group: pd.DataFrame, 包含测试集 'row' 和 'col' 两列（用户-物品）

    返回:
        float: 该组的平均 Recall@20
    """
    # 构建测试集字典：用户 -> 测试集真实物品集合
    test_dict = df_test_group.groupby("row")["col"].apply(set).to_dict()

    recalls = []
    for user_id, true_items in test_dict.items():
        recommended_items = set(pred_dict.get(user_id, []))  # 取该用户预测Top20
        hits = len(recommended_items & true_items)  # 交集
        recall = hits / len(true_items) if len(true_items) > 0 else 0
        recalls.append(recall)

    return np.mean(recalls)


def train_predict_group_fusion(
    group_name, df_train_group, df_test_group, algo_weights=None
):
    """
    对一个用户组进行训练和预测，融合多算法推荐结果生成最终 Top20 推荐
    流程：
        1️⃣ 每个算法生成 Top200 候选（排除训练集已有交互）
        2️⃣ 根据权重累加分数
        3️⃣ 从融合候选中取最终 Top20
    """
    from collections import defaultdict

    if algo_weights is None:
        algo_weights = {algo: 1.0 for algo in group_models[group_name]}

    pred_dict = {}
    user_ids = df_test_group["row"].unique()

    # -------------------- 1️⃣ 构建训练稀疏矩阵 --------------------
    URM_train = csr_matrix(
        (np.ones(len(df_train_group)), (df_train_group["row"], df_train_group["col"])),
        shape=(n_users, n_items),
    )

    # -------------------- 2️⃣ 构建训练集字典，用于排除已交互 item --------------------
    user_train_items = df_train_group.groupby("row")["col"].apply(set).to_dict()

    # -------------------- 3️⃣ 初始化每个用户的累积分数 --------------------
    user_item_scores = {uid: defaultdict(float) for uid in user_ids}

    # -------------------- 4️⃣ 遍历每个算法生成候选 Top200 并加权 --------------------
    for algo_name in group_models[group_name]:
        params = fixed_params[group_name].get(algo_name, {})
        weight = algo_weights.get(algo_name, 1.0)
        if weight <= 0.0:
            continue

        # 初始化模型并 fit
        if algo_name == "EASE":
            model = EASE_R_Recommender(URM_train)
            l2_norm = params.get("l2", 1000)
            topK = params.get("topK", None)
            model.fit(l2_norm=l2_norm)
        elif algo_name == "SLIM":
            model = SLIMElasticNetRecommender(URM_train)
            model.fit(
                topK=params.get("topK", 100), l1_ratio=params.get("l1_ratio", 0.01)
            )
        elif algo_name == "ItemKNN":
            model = ItemKNNCFRecommender(URM_train)
            model.fit(topK=params.get("topK", 100), shrink=params.get("shrink", 10))
        elif algo_name == "Graph":
            model = P3alphaRecommender(URM_train)
            model.fit(topK=params.get("topK", 100), alpha=params.get("alpha", 0.5))
        else:
            continue

        # 对每个用户生成 Top200 候选并排除训练集 item
        # 对每个用户生成 Top200 候选并排除训练集 item
        # 不使用 exclude_items，全部用 Python 过滤
        for uid in user_ids:
            train_items = user_train_items.get(uid, set())

            # 获取模型推荐 Top200
            top_items, scores = model.recommend(uid, cutoff=200, return_scores=True)

            # 强制 Python 过滤训练集 item
            filtered_items_scores = []
            for item, score in zip(top_items, scores):
                if item in train_items:
                    continue
                # 保证 score 是标量
                # 强制 Python 过滤训练集 item
                filtered_items_scores = []
                for item, score in zip(top_items, scores):
                    if item in train_items:
                        continue
                    # 安全转换 score 为 float
                    if isinstance(score, np.ndarray):
                        if score.size == 1:
                            score = float(score.item())
                        else:
                            # 如果数组长度 >1，取第一个元素作为分数
                            score = float(score[0])
                    else:
                        score = float(score)
                    filtered_items_scores.append((item, score))

                filtered_items_scores.append((item, score))

            top_items = [item for item, _ in filtered_items_scores]
            scores = [score for _, score in filtered_items_scores]

            # 加权累加
            for item, score in zip(top_items, scores):
                user_item_scores[uid][item] += score * weight

    # -------------------- 5️⃣ 从融合候选中选出最终 Top20 --------------------
    for uid, item_score_dict in user_item_scores.items():
        sorted_items = sorted(item_score_dict.items(), key=lambda x: x[1], reverse=True)
        pred_dict[uid] = [item for item, _ in sorted_items[:20]]

    return pred_dict


# ==========================
# 9. 对每组预测并计算 Recall@20 (融合)
# ==========================
for group_name in ["low", "mid", "high"]:
    df_train_group = group_splits[group_name]["train"]
    df_test_group = group_splits[group_name]["test"]

    # 使用融合预测（每个算法 200 个，按权重加分）
    pred_dict = train_predict_group_fusion(
        group_name, df_train_group, df_test_group, algo_weights=algo_weights[group_name]
    )

    # 计算 Recall@20
    recall = recall_at_20_group(pred_dict, df_test_group)
    print(f"Group '{group_name}': Recall@20 = {recall:.4f}")
    print("=" * 50)
