# notebooks\Gemini_Hybird.py
# import sys
# import os
# import logging
# import numpy as np
# import pandas as pd
# from scipy.sparse import csr_matrix
# from tqdm import tqdm
# import datetime
# import gc

# # ==========================
# # 1. 路径与环境配置
# # ==========================
# current_dir = os.path.dirname(os.path.abspath(__file__))
# project_root = os.path.abspath(os.path.join(current_dir, ".."))
# sys.path.append(project_root)

# # 导入你提供的 5 个算法相关的类
# from Recommenders.EASE_R.EASE_R_Recommender import EASE_R_Recommender
# from Recommenders.SLIM.SLIMElasticNetRecommender import SLIMElasticNetRecommender
# from Recommenders.GraphBased.P3alphaRecommender import P3alphaRecommender

# # ==========================
# # 2. 数据加载
# # ==========================
# print("正在加载数据...")
# train_csv = os.path.join(project_root, "data/data_train.csv")
# target_users_csv = os.path.join(project_root, "data/data_target_users_test.csv")

# df_train = pd.read_csv(train_csv)
# df_target_users = pd.read_csv(target_users_csv)
# target_user_ids = df_target_users["user_id"].values

# n_users = df_train["row"].max() + 1
# n_items = df_train["col"].max() + 1

# URM_all = csr_matrix(
#     (np.ones(len(df_train)), (df_train["row"], df_train["col"])),
#     shape=(n_users, n_items),
# )

# # 用于存储融合分数的矩阵 (32G 内存绰绰有余)
# # Shape: (目标用户数, 总物品数)
# ensemble_scores = np.zeros((len(target_user_ids), n_items), dtype=np.float32)


# def normalize_scores(scores):
#     """归一化：将分值统一到 [0, 1] 空间，确保不同模型可比"""
#     s_min = scores.min(axis=1, keepdims=True)
#     s_max = scores.max(axis=1, keepdims=True)
#     return (scores - s_min) / (s_max - s_min + 1e-9)


# # ==========================
# # 3. 核心融合逻辑 (串行执行以节省内存)
# # ==========================

# # --- [模型 1: EASE] 权重 1.0 (你的最强单模) ---
# print("\n[1/3] 正在运行 EASE_R...")
# ease = EASE_R_Recommender(URM_all)
# # 参数来自你的 EASE_pipeline.log
# ease.fit(l2_norm=1420, topK=None)
# s = ease._compute_item_score(target_user_ids)
# ensemble_scores += 1.0 * normalize_scores(s)
# del ease, s
# gc.collect()

# # --- [模型 2: SLIM ElasticNet] 权重 0.8 (结构互补) ---
# print("\n[2/3] 正在运行 SLIM ElasticNet...")
# slim = SLIMElasticNetRecommender(URM_all)
# # 参数参考你之前的搜索结果
# slim.fit(topK=1000, l1_ratio=1e-4, alpha=0.01)
# s = slim._compute_item_score(target_user_ids)
# ensemble_scores += 0.8 * normalize_scores(s)
# del slim, s
# gc.collect()

# # --- [模型 3: P3alpha] 权重 0.4 (引入长尾和多样性) ---
# print("\n[3/3] 正在运行 P3alpha (带流行度优化)...")
# # 流行度惩罚逻辑：惩罚高频物品
# pop = np.array(URM_all.sum(axis=0)).flatten()
# penalty = 1.0 / (1.0 + 0.3 * (pop / np.median(pop) - 1))
# penalty[pop <= np.median(pop)] = 1.0
# URM_penalized = URM_all.dot(csr_matrix(np.diag(penalty)))

# p3a = P3alphaRecommender(URM_penalized)
# p3a.fit(topK=155, alpha=0.8, normalize_similarity=True)
# s = p3a._compute_item_score(target_user_ids)
# ensemble_scores += 0.4 * normalize_scores(s)
# del p3a, s, URM_penalized
# gc.collect()

# # ==========================
# # 4. 排除已购项 & 生成推荐
# # ==========================
# print("\n正在排除用户已交互物品并计算 Top 20...")

# for i, user_id in enumerate(tqdm(target_user_ids, desc="Final Ranking")):
#     # 获取该用户在 URM_all 中已经看过的物品索引
#     start_pos = URM_all.indptr[user_id]
#     end_pos = URM_all.indptr[user_id + 1]
#     seen_items = URM_all.indices[start_pos:end_pos]

#     # 在总分中屏蔽掉这些物品
#     ensemble_scores[i, seen_items] = -np.inf

# # 获取 Top 20
# final_recommendations = []
# for i in range(len(target_user_ids)):
#     # 按照分数降序排列，取前 20 个索引
#     top_20_indices = np.argsort(-ensemble_scores[i, :])[:20]
#     final_recommendations.append(" ".join(map(str, top_20_indices)))

# # ==========================
# # 5. 生成提交文件
# # ==========================
# output_dir = os.path.join(project_root, "data/output_data")
# os.makedirs(output_dir, exist_ok=True)

# timestamp = datetime.datetime.now().strftime("%m%d_%H%M")
# filename = f"Gemini_Hybrid_Submission_{timestamp}.csv"
# submission_path = os.path.join(output_dir, filename)

# submission_df = pd.DataFrame(
#     {"user_id": target_user_ids, "item_list": final_recommendations}
# )
# submission_df.to_csv(submission_path, index=False)

# print(f"\n✅ 完完整整！融合文件已生成：{submission_path}")
# print("预计提分：基于 EASE 0.343，融合后有望冲击 0.36+")
# ==========================


import sys, os, gc, datetime
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from tqdm import tqdm

# ==========================
# 1. 路径与环境配置
# ==========================
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
sys.path.append(project_root)

from Recommenders.EASE_R.EASE_R_Recommender import EASE_R_Recommender
from Recommenders.SLIM.SLIMElasticNetRecommender import SLIMElasticNetRecommender
from Recommenders.GraphBased.P3alphaRecommender import P3alphaRecommender
from Recommenders.GraphBased.RP3betaRecommender import RP3betaRecommender  # 必须导入
from Evaluation.Evaluator import EvaluatorHoldout

# ==========================
# 2. 数据处理
# ==========================
print("\n[Step 1] 正在加载数据...")
train_csv = os.path.join(project_root, "data/data_train.csv")
df_all = pd.read_csv(train_csv)
n_users, n_items = df_all["row"].max() + 1, df_all["col"].max() + 1

train_indices, val_indices = [], []
np.random.seed(42)
for user_id, group in tqdm(df_all.groupby("row"), desc="User Splitting"):
    idx = group.index.values
    if len(idx) >= 2:
        np.random.shuffle(idx)
        split = max(1, int(0.8 * len(idx)))
        train_indices.extend(idx[:split])
        val_indices.extend(idx[split:])
    else:
        train_indices.extend(idx)

URM_train = csr_matrix(
    (
        np.ones(len(train_indices)),
        (df_all.loc[train_indices, "row"], df_all.loc[train_indices, "col"]),
    ),
    shape=(n_users, n_items),
)
URM_val = csr_matrix(
    (
        np.ones(len(val_indices)),
        (df_all.loc[val_indices, "row"], df_all.loc[val_indices, "col"]),
    ),
    shape=(n_users, n_items),
)
URM_all = csr_matrix(
    (np.ones(len(df_all)), (df_all["row"], df_all["col"])), shape=(n_users, n_items)
)

# !!! 修复点：定义 val_users !!!
val_users = np.unique(df_all.loc[val_indices, "row"].values)


def normalize_scores(scores):
    s_min = scores.min(axis=1, keepdims=True)
    s_max = scores.max(axis=1, keepdims=True)
    return (scores - s_min) / (s_max - s_min + 1e-9)


# ==========================
# 3. 本地验证
# ==========================
class ValidationWrapper:
    def __init__(self, URM_train, val_users, val_scores):
        self.URM_train = URM_train
        self.val_users = val_users
        self.val_scores = val_scores
        self.RECOMMENDER_NAME = "EnsembleRecommender"

    def recommend(
        self,
        user_id_array,
        cutoff=20,
        remove_seen_flag=True,
        remove_top_pop_flag=False,
        remove_custom_items_flag=False,
        return_scores=False,
        **kwargs,
    ):
        """
        按照 Evaluator.py 的要求实现的 recommend 接口
        """
        # 统一处理输入：确保 user_id_array 是可迭代的数组
        if np.isscalar(user_id_array):
            user_id_array = np.atleast_1d(user_id_array)

        recommended_items_batch_list = []
        scores_batch = []

        for user_id in user_id_array:
            # 1. 查找用户在 val_scores 中的位置
            idx_list = np.where(self.val_users == user_id)[0]

            if len(idx_list) == 0:
                # 防御性编程：如果用户不在分出来的验证集中，返回全零分数和空推荐
                user_scores = np.zeros(self.val_scores.shape[1])
            else:
                user_scores = self.val_scores[idx_list[0], :].copy()

            # 2. 排序获取 TopK (因为你在 Step 2 已经做过 Mask -inf 了，这里直接拿)
            # 使用 argpartition 提速，因为我们只需要前 cutoff 个
            relevant_items_partition = np.argsort(-user_scores)[:cutoff]

            recommended_items_batch_list.append(relevant_items_partition)
            scores_batch.append(user_scores)

        # 转换为 Evaluator 要求的格式
        scores_batch = np.array(scores_batch)

        if return_scores:
            return recommended_items_batch_list, scores_batch
        else:
            return recommended_items_batch_list

    def get_URM_train(self):
        return self.URM_train

    def _compute_item_score(self, user_id_array, items_to_compute=None):
        # 兼容性方法
        user_positions = [np.where(self.val_users == u)[0][0] for u in user_id_array]
        return self.val_scores[user_positions, :]

    # 老师的代码里调用了这两个方法，建议补上以免报错
    def set_items_to_ignore(self, items_to_ignore):
        pass

    def reset_items_to_ignore(self):
        pass


print("\n[Step 2] 正在进行本地验证...")
val_ensemble_scores = np.zeros((len(val_users), n_items), dtype=np.float32)

# EASE
ease = EASE_R_Recommender(URM_train)
ease.fit(l2_norm=1420)
val_ensemble_scores += 1.0 * normalize_scores(ease._compute_item_score(val_users))
del ease
gc.collect()

# SLIM
slim = SLIMElasticNetRecommender(URM_train)
slim.fit(topK=1000, l1_ratio=1e-4, alpha=0.01)
val_ensemble_scores += 0.8 * normalize_scores(slim._compute_item_score(val_users))
del slim
gc.collect()

# RP3beta
graph = RP3betaRecommender(URM_train)
graph.fit(topK=155, alpha=0.8, beta=0.2)
val_ensemble_scores += 0.4 * normalize_scores(graph._compute_item_score(val_users))
del graph
gc.collect()

# Mask Seen
for i, user_id in enumerate(val_users):
    start, end = URM_train.indptr[user_id], URM_train.indptr[user_id + 1]
    val_ensemble_scores[i, URM_train.indices[start:end]] = -np.inf

evaluator_val = EvaluatorHoldout(URM_val, cutoff_list=[20])
wrapper = ValidationWrapper(URM_train, val_users, val_ensemble_scores)
result_df, _ = evaluator_val.evaluateRecommender(wrapper)
local_recall = (
    result_df.loc[20]["RECALL"]
    if isinstance(result_df, pd.DataFrame)
    else result_df[20]["RECALL"]
)
print(f"🔥 本地 Recall@20: {local_recall:.5f}")

# ==========================
# 4. 全量生成
# ==========================
print("\n[Step 3] 正在生成最终提交...")
df_target = pd.read_csv(os.path.join(project_root, "data/data_target_users_test.csv"))
target_user_ids = df_target["user_id"].values
final_scores = np.zeros((len(target_user_ids), n_items), dtype=np.float32)

# 为了绝对安全，每个模型跑完存一个临时文件
# EASE
ease = EASE_R_Recommender(URM_all)
ease.fit(l2_norm=1420)
final_scores += 1.0 * normalize_scores(ease._compute_item_score(target_user_ids))
del ease
gc.collect()

# SLIM (最耗时的，存一下分数)
slim = SLIMElasticNetRecommender(URM_all)
slim.fit(topK=1000, l1_ratio=1e-4, alpha=0.01)
final_scores += 0.8 * normalize_scores(slim._compute_item_score(target_user_ids))
del slim
gc.collect()

# RP3beta (全量保持一致)
graph = RP3betaRecommender(URM_all)
graph.fit(topK=155, alpha=0.8, beta=0.2)
final_scores += 0.4 * normalize_scores(graph._compute_item_score(target_user_ids))
del graph
gc.collect()

for i, user_id in enumerate(tqdm(target_user_ids, desc="Final Masking")):
    final_scores[
        i, URM_all.indices[URM_all.indptr[user_id] : URM_all.indptr[user_id + 1]]
    ] = -np.inf

recommendations = [
    " ".join(map(str, np.argsort(-final_scores[i, :])[:20]))
    for i in range(len(target_user_ids))
]

output_dir = os.path.join(project_root, "data/output_data")
os.makedirs(output_dir, exist_ok=True)
fn = f"Hybrid_Fixed_{datetime.datetime.now().strftime('%m%d_%H%M')}.csv"
pd.DataFrame({"user_id": target_user_ids, "item_list": recommendations}).to_csv(
    os.path.join(output_dir, fn), index=False
)
print(f"✅ 成功生成提交文件：{fn}")
