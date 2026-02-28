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

# ======== 日志输出行数 ========
logger.info(f"Total train interactions: {len(df_train_split)}")
logger.info(f"Total validation interactions: {len(df_val_split)}")

# ======== 保存 CSV ========
Hybird_train_csv_path = os.path.join(log_dir, "Hybird_train_split.csv")
Hybird_val_csv_path = os.path.join(log_dir, "Hybird_val_split.csv")

df_train_split[["row", "col"]].to_csv(Hybird_train_csv_path, index=False)
df_val_split[["row", "col"]].to_csv(Hybird_val_csv_path, index=False)
logger.info(f"Train split saved at: {Hybird_train_csv_path}")
logger.info(f"Validation split saved at: {Hybird_val_csv_path}")

# ==========================
# 3b. User grouping by interactions
# ==========================
logger.info("===== 3b. User grouping based on actual data distribution =====")

# 计算每个用户的完整交互次数（基于URM_all）
user_interactions_full = np.array(URM_all.sum(axis=1)).ravel()

# 分析数据分布
print("\n=== 用户交互分布分析 ===")
print(f"总用户数: {len(user_interactions_full)}")
print(f"最小交互数: {user_interactions_full.min()}")
print(f"最大交互数: {user_interactions_full.max()}")
print(f"平均交互数: {user_interactions_full.mean():.2f}")
print(f"中位数交互数: {np.median(user_interactions_full)}")

# 计算百分位数
percentiles = [25, 50, 75, 90, 95]
for p in percentiles:
    value = np.percentile(user_interactions_full, p)
    print(f"{p}% 分位数: {value:.1f}")

# 考虑到实现简单，建议使用三分组：
low_thresh = np.percentile(user_interactions_full, 33)  # 33%分位
mid_thresh = np.percentile(user_interactions_full, 66)  # 66%分位

# 创建用户分组字典
user_group_dict = {}
for user_id, n_interactions in enumerate(user_interactions_full):
    if n_interactions <= low_thresh:
        user_group_dict[user_id] = "low"
    elif n_interactions <= mid_thresh:
        user_group_dict[user_id] = "mid"
    else:
        user_group_dict[user_id] = "high"

# 统计分组结果
low_count = sum(1 for g in user_group_dict.values() if g == "low")
mid_count = sum(1 for g in user_group_dict.values() if g == "mid")
high_count = sum(1 for g in user_group_dict.values() if g == "high")

logger.info("User grouping results:")
logger.info(
    f"  Thresholds: low <= {low_thresh:.0f}, mid <= {mid_thresh:.0f}, high > {mid_thresh:.0f}"
)
logger.info(
    f"  Group distribution: low={low_count} ({low_count/len(user_group_dict)*100:.1f}%), "
    f"mid={mid_count} ({mid_count/len(user_group_dict)*100:.1f}%), "
    f"high={high_count} ({high_count/len(user_group_dict)*100:.1f}%)"
)


# ==========================
# 3c. Save user groups to CSV
# ==========================
logger.info("===== 3c. Saving user groups to CSV =====")

# 准备三组用户列表
low_users = [uid for uid, g in user_group_dict.items() if g == "low"]
mid_users = [uid for uid, g in user_group_dict.items() if g == "mid"]
high_users = [uid for uid, g in user_group_dict.items() if g == "high"]

# 为了保证 CSV 三列对齐，找出最长的列表长度
max_len = max(len(low_users), len(mid_users), len(high_users))

# 补齐短列表为空值
low_users += ["" for _ in range(max_len - len(low_users))]
mid_users += ["" for _ in range(max_len - len(mid_users))]
high_users += ["" for _ in range(max_len - len(high_users))]

# 构造 DataFrame
user_groups_df = pd.DataFrame({"low": low_users, "mid": mid_users, "high": high_users})

# 保存到 log 目录
user_groups_csv_path = os.path.join(log_dir, "user_groups.csv")
user_groups_df.to_csv(user_groups_csv_path, index=False)
logger.info(f"User groups CSV saved at: {user_groups_csv_path}")


# ==========================
# 保存每组用户的训练/验证集合并 CSV
# ==========================
groups_dir = os.path.join(log_dir, "groups")
os.makedirs(groups_dir, exist_ok=True)

for g in ["low", "mid", "high"]:
    users = [uid for uid, grp in user_group_dict.items() if grp == g]

    rows = []
    for u in users:
        # 找训练集的 item
        train_items = df_train_split[df_train_split["row"] == u]["col"].tolist()
        train_str = " ".join(map(str, train_items))

        # 找验证集的 item
        val_items = df_val_split[df_val_split["row"] == u]["col"].tolist()
        val_str = " ".join(map(str, val_items))

        rows.append([u, train_str, val_str])

    df_group = pd.DataFrame(rows, columns=["user_id", "train_item_id", "val_item_id"])

    # 保存 CSV
    path_g = os.path.join(groups_dir, f"{g}_data.csv")
    df_group.to_csv(path_g, index=False)
    logger.info(f"Group {g} train/val CSV saved: {path_g}")


# ==========================
# 4. Initialize recommenders with fixed parameters (局部 URM + 映射)
# ==========================
logger.info("===== 4. Initializing models with fixed parameters =====")

# ==========================
# 用户组 -> 模型映射
# ==========================
group_models = {
    "low": ["EASE", "ItemKNN", "Graph"],
    "mid": ["EASE", "SLIM", "ItemKNN", "Graph"],
    "high": ["EASE", "SLIM", "ItemKNN", "Graph"],
}

fixed_params = {
    "low": {
        "SLIM": {"topK": 100, "l1_ratio": 0.01},
        "ItemKNN": {"topK": 50, "shrink": 20},
        "Graph": {"alpha": 0.5, "topK": 100},
    },
    "mid": {
        "SLIM": {"topK": 200, "l1_ratio": 0.01},
        "ItemKNN": {"topK": 100, "shrink": 10},
        "Graph": {"alpha": 0.6, "topK": 200},
    },
    "high": {
        "SLIM": {"topK": 300, "l1_ratio": 0.001},
        "ItemKNN": {"topK": 150, "shrink": 5},
        "Graph": {"alpha": 0.7, "topK": 300},
    },
}

weights_per_group = {
    g: {m: 1.0 / len(group_models[g]) for m in group_models[g]} for g in group_models
}

# ==========================
# 6. Build group URMs + mappings
# ==========================
models_per_group = {}
local_id_maps = {}
global_to_local_maps = {}

for g in group_models:
    users = [u for u in range(n_users) if user_group_dict[u] == g]
    local_id_maps[g] = users
    global_to_local_maps[g] = {u: i for i, u in enumerate(users)}

    URM_g = URM_train[users, :]

    models_per_group[g] = {}

    for m in group_models[g]:
        if m == "EASE":
            model = EASE_R_Recommender(URM_g)
            # ★ 关键修复：给 EASE 一个初始可用的 fit
            model.fit(l2_norm=0.1)

        elif m == "SLIM":
            model = SLIMElasticNetRecommender(URM_g)
            model.fit(**fixed_params[g][m])

        elif m == "ItemKNN":
            model = ItemKNNCFRecommender(URM_g)
            model.fit(**fixed_params[g][m])

        elif m == "Graph":
            model = P3alphaRecommender(URM_g)
            model.fit(**fixed_params[g][m])

        models_per_group[g][m] = model

logger.info("Models initialized")


# ==========================
# 7. Recall@20
# ==========================
def recall_at_20(rec, rel):
    if len(rel) == 0:
        return 0.0
    return len(set(rec) & set(rel)) / len(rel)


# ==========================
# 8. Recommendation
# ==========================
def recommend_user(u, g):
    lid = global_to_local_maps[g][u]
    scores = {}

    for m, model in models_per_group[g].items():
        w = weights_per_group[g][m]
        if w <= 0:
            continue
        s = model._compute_item_score(lid).ravel()
        top = np.argsort(-s)[:1000]
        for r, i in enumerate(top):
            scores[i] = scores.get(i, 0) + w / (r + 1)

    return [i for i, _ in sorted(scores.items(), key=lambda x: -x[1])[:20]]


# ==========================
# 9. Bayesian optimization (EASE + weight)
# ==========================
logger.info("===== 9. Bayesian optimization of weights =====")
logger.info("===== 9. Bayesian optimization of EASE per group =====")

for g in group_models:

    logger.info(f"--- Optimizing EASE for group {g} ---")

    users = local_id_maps[g]
    URM_g_train = URM_train[users, :]
    URM_g_val = URM_val[users, :]

    evaluator_validation = EvaluatorHoldout(URM_g_val, cutoff_list=[20])

    output_dir = os.path.join(log_dir, f"EASE_{g}/")
    os.makedirs(output_dir, exist_ok=True)

    search = SearchBayesianSkopt(
        recommender_class=EASE_R_Recommender,
        evaluator_validation=evaluator_validation,
        evaluator_test=None,
        # output_folder_path=output_dir,  # ⭐ 必须在这里
        verbose=True,
    )
    print(dir(search))  # 查看可用属性和方法

    search_input = SearchInputRecommenderArgs(
        CONSTRUCTOR_POSITIONAL_ARGS=[URM_g_train],
        CONSTRUCTOR_KEYWORD_ARGS={},
        FIT_POSITIONAL_ARGS=[],
        FIT_KEYWORD_ARGS={},
    )

    hyperparameter_space = {"l2_norm": Real(1, 1e3, prior="log-uniform")}

    search.search(
        recommender_input_args=search_input,
        hyperparameter_search_space=hyperparameter_space,
        metric_to_optimize="RECALL",
        cutoff_to_optimize=20,
        n_cases=25,
        n_random_starts=10,
        output_folder_path=output_dir,
        output_file_name_root="EASE_R_Bayes",
    )

    # ===== 获取最优超参数 =====
    best_index = search.metadata_dict["hyperparameters_best_index"]
    best_l2 = search.metadata_dict["hyperparameters_df"].iloc[best_index]["l2_norm"]

    print(f"[{g}] Best EASE l2_norm = {best_l2}")

    # ===== 用最优超参数重新 fit 模型 =====
    models_per_group[g]["EASE"].fit(l2_norm=best_l2)

    # ===== 打印验证结果 =====
    df_val_results = search.metadata_dict["result_on_validation_df"]

    print("\n===== AVAILABLE COLUMNS IN VALIDATION RESULTS =====")
    print(df_val_results.columns.tolist())

    print("\n===== FIRST ROW OF VALIDATION RESULTS =====")
    print(df_val_results.iloc[0])

    # ===== 如果需要，可以打印对应最优索引的指标 =====
    best_metrics = df_val_results.iloc[best_index]
    print("\n===== METRICS OF BEST CONFIGURATION =====")
    print(best_metrics)

# ==========================
# 9. Optimize weights (Recall@20)
# ==========================
URM_val1 = {}
URM_train1 = {}
# URM_test1 = {}

# ==========================
# 定义 groups 字典
# ==========================
groups = {
    "low": local_id_maps["low"],
    "mid": local_id_maps["mid"],
    "high": local_id_maps["high"],
}
for g in groups:  # 直接用 "low"/"mid"/"high"
    group_users_global = groups[g]  # list of GLOBAL user ids

    URM_train1[g] = URM_train[group_users_global, :].tocsr()
    URM_val1[g] = URM_val[group_users_global, :].tocsr()
    # URM_test1[g] = URM_test[group_users_global, :].tocsr()


# def optimize_weights(g, n_trials=60):

#     best_rec = -1
#     best_w = None
#     # users = local_id_maps[g]
#     users = range(URM_val1[g].shape[0])  # ✅ local ids

#     for _ in range(n_trials):
#         raw = np.random.rand(len(group_models[g]))
#         raw /= raw.sum()

#         weights = {m: raw[i] for i, m in enumerate(group_models[g])}
#         weights_per_group[g] = weights

#         recalls = []
#         for u in users:
#             if URM_val1[g][u].nnz == 0:
#                 continue
#             rec = recommend_user(u, g)
#             rel = URM_val1[g][u].indices
#             recalls.append(recall_at_20(rec, rel))

#         if len(recalls) == 0:
#             continue

#         mean_rec = np.mean(recalls)
#         if mean_rec > best_rec:
#             best_rec = mean_rec
#             best_w = weights.copy()


#     return best_w, best_rec
def optimize_weights(g, n_trials=10):

    best_rec = -1
    best_w = None

    users = local_id_maps[g]  # ✅ GLOBAL user ids

    for _ in range(n_trials):
        raw = np.random.rand(len(group_models[g]))
        raw /= raw.sum()

        weights = {m: raw[i] for i, m in enumerate(group_models[g])}
        weights_per_group[g] = weights

        recalls = []

        for u in users:
            lid = global_to_local_maps[g][u]  # ✅ 显式映射

            if URM_val1[g][lid].nnz == 0:
                continue

            rec = recommend_user(u, g)  # ✅ u 是 global id
            rel = URM_val1[g][lid].indices  # ✅ lid 用在 URM

            recalls.append(recall_at_20(rec, rel))

        if len(recalls) == 0:
            continue

        mean_rec = np.mean(recalls)
        if mean_rec > best_rec:
            best_rec = mean_rec
            best_w = weights.copy()

    return best_w, best_rec


# ==========================
# 优化权重并记录日志
# ==========================
for g in group_models:
    # 调用优化函数找到最佳权重和对应Recall@20
    best_weights, best_recall = optimize_weights(g)

    # 更新全局权重字典
    weights_per_group[g] = best_weights

    # 打印优化信息到日志
    logger.info(f"[{g}] Best weights: {best_weights}, Recall@20={best_recall:.5f}")

    # 打印每个模型最终权重
    logger.info(f"=== Group {g} final weights ===")
    for m in group_models[g]:
        logger.info(f"{m}: weight={weights_per_group[g][m]:.3f}")

# ==========================
# 11. Submission
# ==========================
# out = []
# for u in tqdm(df_target_users["user_id"].values):
#     g = user_group_dict.get(u, "low")
#     recs = recommend_user(u, g)
#     out.append([u, " ".join(map(str, recs))])

# df_out = pd.DataFrame(out, columns=["user_id", "item_list"])
# out_path = os.path.join(project_root, "data/output_data/TEST-submission.csv")
# df_out.to_csv(out_path, index=False)
import datetime
import json

now = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

# Submission
out = []
for u in df_target_users["user_id"].values:
    g = user_group_dict.get(u, "low")
    recs = recommend_user(u, g)
    out.append([u, " ".join(map(str, recs))])

df_out = pd.DataFrame(out, columns=["user_id", "item_list"])
out_path = os.path.join(project_root, f"data/output_data/TEST-submission_{now}.csv")
df_out.to_csv(out_path, index=False)

# 保存算法+参数信息
algos_info = {
    g: {
        m: {
            "params": fixed_params.get(g, {}).get(m, {}),
            "weight": weights_per_group[g][m],
        }
        for m in group_models[g]
    }
    for g in group_models
}
meta_path = os.path.join(
    project_root, f"data/output_data/TEST-submission_metadata_{now}.json"
)
with open(meta_path, "w") as f:
    json.dump(algos_info, f, indent=4)

logger.info("Submission generated")
