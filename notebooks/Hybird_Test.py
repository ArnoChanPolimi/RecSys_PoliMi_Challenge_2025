# notebooks\Hybird_Recommender.py
import sys
import os
import logging
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import datetime
import json

# ==========================
# Project root & path setup
# ==========================
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
sys.path.append(project_root)

# ==========================
# Logging configuration
# ==========================
log_dir = os.path.join(project_root, "log", "Hybird")
os.makedirs(log_dir, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(os.path.join(log_dir, "Hybrid_pipeline_fixed.log")),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)

# 导入推荐算法 - 只导入实际使用的
try:
    from Recommenders.EASE_R.EASE_R_Recommender import EASE_R_Recommender
    from Recommenders.SLIM.SLIMElasticNetRecommender import SLIMElasticNetRecommender
    from Recommenders.KNN.ItemKNNCFRecommender import ItemKNNCFRecommender
    from Recommenders.GraphBased.P3alphaRecommender import P3alphaRecommender

    logger.info("All recommenders imported successfully")
except ImportError as e:
    print(f"Import error: {e}")
    print("Please check your recommender implementations")
    sys.exit(1)


logger.info(
    "\n============================ Start FIXED VERSION ===========================\n"
)

# ==========================
# 1. Load data
# ==========================
logger.info("===== 1. Loading data =====")

# 使用相对路径
data_dir = os.path.join(project_root, "data")
train_csv = os.path.join(data_dir, "data_train.csv")
target_users_csv = os.path.join(data_dir, "data_target_users_test.csv")

try:
    df_train = pd.read_csv(train_csv)
    logger.info(f"Training data loaded, shape={df_train.shape}")
    print(f"Training data: {df_train.shape[0]} rows, {df_train.shape[1]} columns")
except Exception as e:
    logger.error(f"Failed to load training data: {e}")
    print(f"Error loading {train_csv}: {e}")
    sys.exit(1)

try:
    df_target_users = pd.read_csv(target_users_csv)
    logger.info(f"Target users loaded, shape={df_target_users.shape}")
    print(f"Target users: {df_target_users['user_id'].nunique()} unique users")
except Exception as e:
    logger.error(f"Failed to load target users: {e}")
    print(f"Error loading {target_users_csv}: {e}")
    sys.exit(1)

# ==========================
# 2. Build URM
# ==========================
logger.info("===== 2. Building URM =====")

n_users = df_train["row"].max() + 1
n_items = df_train["col"].max() + 1
logger.info(f"Number of users: {n_users}, Number of items: {n_items}")

URM_all = csr_matrix(
    (np.ones(len(df_train)), (df_train["row"], df_train["col"])),
    shape=(n_users, n_items),
)
logger.info(f"URM_all built, shape={URM_all.shape}, nnz={URM_all.nnz}")

# ==========================
# 3. Split train/validation sets
# ==========================
logger.info("===== 3. Splitting train/validation sets =====")

train_rows, val_rows = [], []

# 对每个用户进行分割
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

logger.info(f"Train shape: {URM_train.shape}, nnz={URM_train.nnz}")
logger.info(f"Val shape: {URM_val.shape}, nnz={URM_val.nnz}")

# ==========================
# 4. User grouping - 固定三分组
# ==========================
logger.info("===== 4. User grouping (fixed 3 groups) =====")

# 计算每个用户的交互次数
user_interactions = np.array(URM_all.sum(axis=1)).ravel()

# 使用固定阈值分组（简单直接）
# 按交互次数排序
sorted_interactions = np.sort(user_interactions)

# 三等分
low_threshold = sorted_interactions[len(sorted_interactions) // 3]
mid_threshold = sorted_interactions[2 * len(sorted_interactions) // 3]

user_group_dict = {}
for user_id in range(n_users):
    interactions = user_interactions[user_id]
    if interactions <= low_threshold:
        user_group_dict[user_id] = "low"
    elif interactions <= mid_threshold:
        user_group_dict[user_id] = "mid"
    else:
        user_group_dict[user_id] = "high"

# 统计
group_counts = {"low": 0, "mid": 0, "high": 0}
for group in user_group_dict.values():
    group_counts[group] += 1

logger.info(f"Group distribution: {group_counts}")
for group, count in group_counts.items():
    percentage = count / n_users * 100
    logger.info(f"  {group}: {count} users ({percentage:.1f}%)")

# ==========================
# 5. 固定模型参数和权重
# ==========================
logger.info("===== 5. Setting fixed parameters and weights =====")

# 每个组使用的算法
group_models = {
    "low": ["EASE", "ItemKNN", "Graph"],
    "mid": ["EASE", "SLIM", "ItemKNN", "Graph"],
    "high": ["EASE", "SLIM", "ItemKNN", "Graph"],
}

# 固定参数 - 使用合理的默认值
fixed_params = {
    "low": {
        "EASE": {"l2_norm": 100},
        "SLIM": {"topK": 100, "l1_ratio": 0.01},
        "ItemKNN": {"topK": 50, "shrink": 20},
        "Graph": {"alpha": 0.5, "topK": 100},
    },
    "mid": {
        "EASE": {"l2_norm": 100},
        "SLIM": {"topK": 200, "l1_ratio": 0.01},
        "ItemKNN": {"topK": 100, "shrink": 10},
        "Graph": {"alpha": 0.6, "topK": 200},
    },
    "high": {
        "EASE": {"l2_norm": 100},
        "SLIM": {"topK": 300, "l1_ratio": 0.001},
        "ItemKNN": {"topK": 150, "shrink": 5},
        "Graph": {"alpha": 0.7, "topK": 300},
    },
}

# 固定权重 - 等权重（先跑通，后面再优化）
weights_per_group = {}
for g in group_models:
    n_models = len(group_models[g])
    weights_per_group[g] = {m: 1.0 / n_models for m in group_models[g]}

logger.info("Fixed weights:")
for g in group_models:
    logger.info(f"  {g}: {weights_per_group[g]}")

# ==========================
# 6. 为每个组训练模型
# ==========================
logger.info("===== 6. Training models for each group =====")

models_per_group = {}
global_to_local_maps = {}
group_urms = {}

for g in ["low", "mid", "high"]:
    logger.info(f"--- Processing group: {g} ---")

    # 获取该组的所有用户
    group_users = [
        uid for uid, group_label in user_group_dict.items() if group_label == g
    ]

    if not group_users:
        logger.warning(f"No users in group {g}!")
        continue

    # 创建全局到局部ID的映射
    global_to_local_maps[g] = {
        global_id: local_id for local_id, global_id in enumerate(group_users)
    }

    # 创建该组的URM（训练集）
    group_URM_train = URM_train[group_users, :]
    group_urms[g] = group_URM_train

    logger.info(
        f"  Group {g}: {len(group_users)} users, URM shape: {group_URM_train.shape}"
    )

    # 初始化该组的模型
    models_per_group[g] = {}

    for model_name in group_models[g]:
        try:
            if model_name == "EASE":
                model = EASE_R_Recommender(group_URM_train)
                params = fixed_params[g].get("EASE", {"l2_norm": 100})
                logger.info(f"    Fitting EASE with params: {params}")
                model.fit(**params)

            elif model_name == "SLIM":
                model = SLIMElasticNetRecommender(group_URM_train)
                params = fixed_params[g].get("SLIM", {"topK": 100, "l1_ratio": 0.01})
                logger.info(f"    Fitting SLIM with params: {params}")
                model.fit(**params)

            elif model_name == "ItemKNN":
                model = ItemKNNCFRecommender(group_URM_train)
                params = fixed_params[g].get("ItemKNN", {"topK": 50, "shrink": 20})
                logger.info(f"    Fitting ItemKNN with params: {params}")
                model.fit(**params)

            elif model_name == "Graph":
                model = P3alphaRecommender(group_URM_train)
                params = fixed_params[g].get("Graph", {"alpha": 0.5, "topK": 100})
                logger.info(f"    Fitting P3alpha with params: {params}")
                model.fit(**params)

            models_per_group[g][model_name] = model
            logger.info(f"    ✓ {model_name} trained successfully")

        except Exception as e:
            logger.error(f"    ✗ Failed to train {model_name} for group {g}: {e}")
            # 如果某个模型失败，将其权重设为0
            weights_per_group[g][model_name] = 0


# ==========================
# 7. 为单个用户生成推荐
# ==========================
def recommend_for_user(user_id, group, cutoff=20):
    """
    为指定用户生成推荐
    """
    if group not in models_per_group:
        logger.warning(f"Group {group} not found in models_per_group")
        return []

    if user_id not in global_to_local_maps[group]:
        logger.warning(f"User {user_id} not found in group {group} mapping")
        return []

    # 转换为局部ID
    local_user_id = global_to_local_maps[group][user_id]

    # 初始化分数字典
    item_scores = {}

    # 集成所有模型的预测
    for model_name, model in models_per_group[group].items():
        weight = weights_per_group[group].get(model_name, 0)

        if weight <= 0:
            continue

        try:
            # 获取模型预测的item分数
            scores = model._compute_item_score([local_user_id])
            scores = scores.flatten()

            # 加权累加
            for item_id in range(len(scores)):
                item_scores[item_id] = (
                    item_scores.get(item_id, 0) + weight * scores[item_id]
                )

        except Exception as e:
            logger.error(f"Error in {model_name} for user {user_id}: {e}")

    # 如果没有得到任何分数，返回空列表
    if not item_scores:
        logger.warning(f"No scores generated for user {user_id}")
        return []

    # 按分数排序，取top-k
    recommended_items = sorted(item_scores.items(), key=lambda x: x[1], reverse=True)[
        :cutoff
    ]
    recommended_item_ids = [item[0] for item in recommended_items]

    return recommended_item_ids


# ==========================
# 8. 在验证集上测试（可选，为了验证流程）
# ==========================
logger.info("===== 8. Testing on validation set (optional) =====")


def recall_at_k(recommended, relevant, k=20):
    """计算Recall@k"""
    if len(relevant) == 0:
        return 0.0
    recommended_k = set(recommended[:k])
    relevant_set = set(relevant)
    return len(recommended_k.intersection(relevant_set)) / len(relevant_set)


# 抽样测试一些用户
test_users = []
for group in ["low", "mid", "high"]:
    group_users = [uid for uid, g in user_group_dict.items() if g == group]
    if group_users:
        # 每个组随机选5个用户测试
        np.random.seed(42)
        selected = np.random.choice(
            group_users, min(5, len(group_users)), replace=False
        )
        test_users.extend(selected)

logger.info(f"Testing on {len(test_users)} sample users")

recalls = []
for user_id in test_users:
    group = user_group_dict[user_id]

    # 获取验证集中的真实交互
    val_interactions = URM_val[user_id].indices

    if len(val_interactions) > 0:
        # 生成推荐
        recommendations = recommend_for_user(user_id, group, cutoff=20)

        # 计算recall
        recall = recall_at_k(recommendations, val_interactions, k=20)
        recalls.append(recall)

        if len(recalls) <= 10:  # 只打印前10个
            logger.info(f"  User {user_id} (group={group}): Recall@20 = {recall:.4f}")

if recalls:
    avg_recall = np.mean(recalls)
    logger.info(f"Average Recall@20 on {len(recalls)} test users: {avg_recall:.4f}")

# ==========================
# 9. 为目标用户生成提交文件
# ==========================
logger.info("===== 9. Generating submission for target users =====")

target_user_ids = df_target_users["user_id"].tolist()
logger.info(f"Generating recommendations for {len(target_user_ids)} target users")

all_recommendations = []

for user_id in tqdm(target_user_ids, desc="Generating recommendations"):
    # 确定用户所属组
    group = user_group_dict.get(user_id, "low")  # 默认low组

    # 生成推荐
    recommendations = recommend_for_user(user_id, group, cutoff=20)

    # 转换为空格分隔的字符串
    if recommendations:
        rec_str = " ".join(map(str, recommendations))
    else:
        # 如果没有任何推荐，使用一个简单的回退策略
        # 这里可以改进，但为了简单起见，我们使用该组的热门物品
        logger.warning(f"No recommendations for user {user_id}, using fallback")
        group_users = [uid for uid, g in user_group_dict.items() if g == group]
        if group_users:
            # 计算该组的热门物品
            group_urm = URM_all[group_users, :]
            item_popularity = np.array(group_urm.sum(axis=0)).flatten()
            top_items = np.argsort(-item_popularity)[:20]
            rec_str = " ".join(map(str, top_items.tolist()))
        else:
            # 如果组是空的，使用全局热门
            item_popularity = np.array(URM_all.sum(axis=0)).flatten()
            top_items = np.argsort(-item_popularity)[:20]
            rec_str = " ".join(map(str, top_items.tolist()))

    all_recommendations.append([user_id, rec_str])

# 创建输出目录
output_dir = os.path.join(project_root, "data", "output_data")
os.makedirs(output_dir, exist_ok=True)

# 生成时间戳
timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

# 保存提交文件
df_submission = pd.DataFrame(all_recommendations, columns=["user_id", "item_list"])
submission_path = os.path.join(output_dir, f"submission_fixed_{timestamp}.csv")
df_submission.to_csv(submission_path, index=False)
logger.info(f"Submission saved to: {submission_path}")

# 保存配置信息
config_info = {
    "timestamp": timestamp,
    "n_users": n_users,
    "n_items": n_items,
    "group_distribution": group_counts,
    "group_models": group_models,
    "fixed_params": fixed_params,
    "weights": weights_per_group,
    "validation_recall": avg_recall if "avg_recall" in locals() else "not computed",
}

config_path = os.path.join(output_dir, f"config_fixed_{timestamp}.json")
with open(config_path, "w") as f:
    json.dump(config_info, f, indent=2)

logger.info(f"Configuration saved to: {config_path}")

# ==========================
# 10. 总结
# ==========================
logger.info("\n" + "=" * 50)
logger.info("SUMMARY")
logger.info("=" * 50)
logger.info(f"Total users: {n_users}")
logger.info(f"Total items: {n_items}")
logger.info(f"User groups: {group_counts}")
logger.info(f"Submission file: {submission_path}")
if "avg_recall" in locals():
    logger.info(f"Validation Recall@20 (sample): {avg_recall:.4f}")
logger.info("=" * 50)
logger.info("Pipeline completed successfully!")
