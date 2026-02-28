"""
文件名: Gemini_Final_Ensemble.py
功能描述:
    本代码实现了推荐系统的“全量生产与权重精搜”流程。其核心逻辑是：
    在已确定各子模型最优参数的前提下，通过贝叶斯优化寻找 EASE、SLIM 和 RP3beta
    三个模型之间的最佳分值融合权重（Weight Optimization），并最终生成 Kaggle 提交文件。

主要模块功能:
    1. 【数据工程】: 采用严格的 User-based Split (8:2)，确保验证集能真实反映模型对未见交互的预测能力。
    2. 【模型集成】:
       - EASE_R (线性): 负责全局协同信号。
       - SLIM (稀疏线性): 负责精密的项项关联，支持本地硬盘缓存(slim_temp.pkl)以跳过漫长的训练。
       - RP3beta (图模型): 负责捕捉高阶关系，平滑线性模型的预测。
    3. 【权重调优】: 使用 SearchBayesianSkopt 对 weight_slim 和 weight_rp3b 进行 30 轮迭代搜索。
    4. 【全量预测】: 搜索完成后，自动使用全部训练数据 (URM_all) 重新训练并输出最终 CSV 结果。

技术亮点:
    - 分值归一化 (Min-Max Normalization): 消除不同算法间分值量级的差异。
    - 鲁棒性备份: 针对最耗时的 SLIM 模块做了强制物理落盘保护，防止程序崩溃导致进度丢失。
"""

# notebooks\Gemini_Final_Ensemble.py
import sys, os, gc, datetime
import pickle
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from tqdm import tqdm

# 1. 环境配置
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
sys.path.append(project_root)

from Recommenders.BaseRecommender import BaseRecommender
from HyperparameterTuning.SearchBayesianSkopt import SearchBayesianSkopt
from HyperparameterTuning.SearchAbstractClass import SearchInputRecommenderArgs
from skopt.space import Real
from Evaluation.Evaluator import EvaluatorHoldout

# 导入算法类
from Recommenders.EASE_R.EASE_R_Recommender import EASE_R_Recommender
from Recommenders.SLIM.SLIMElasticNetRecommender import SLIMElasticNetRecommender
from Recommenders.GraphBased.P3alphaRecommender import P3alphaRecommender
from Recommenders.GraphBased.RP3betaRecommender import (
    RP3betaRecommender,
)  # <-- 换成 Beta


# ======================================================
# 定义融合容器类
# ======================================================
# ======================================================
# 定义融合容器类 (RP3beta 版)
# ======================================================
class ScoresHybridRecommender(BaseRecommender):
    RECOMMENDER_NAME = "ScoresHybridRecommender"

    def __init__(self, URM_train, trained_recommenders):
        super(ScoresHybridRecommender, self).__init__(URM_train)
        self.trained_recommenders = trained_recommenders

    def fit(self, weight_slim=0.6, weight_rp3b=0.3):  # <-- 这里的参数名跟着改
        self.w_ease = 1.0
        self.w_slim = weight_slim
        self.w_rp3b = weight_rp3b

    def _compute_item_score(self, user_id_array, items_to_compute=None):
        res_ease = self.trained_recommenders[0]._compute_item_score(
            user_id_array, items_to_compute
        )
        res_slim = self.trained_recommenders[1]._compute_item_score(
            user_id_array, items_to_compute
        )
        res_rp3b = self.trained_recommenders[2]._compute_item_score(
            user_id_array, items_to_compute
        )

        def norm(s):
            s_min = s.min(axis=1, keepdims=True)
            s_max = s.max(axis=1, keepdims=True)
            return (s - s_min) / (s_max - s_min + 1e-9)

        return (
            (self.w_ease * norm(res_ease))
            + (self.w_slim * norm(res_slim))
            + (self.w_rp3b * norm(res_rp3b))
        )


# ======================================================
# 主流程：手动【按用户】划分数据并执行
# ======================================================

# --- Step 1: 按用户手动划分数据 (80% / 20%) ---
print("\n[Step 1] 正在按用户 (User-based) 划分训练集和验证集...")
df_all = pd.read_csv(os.path.join(project_root, "data/data_train.csv"))
n_users = df_all["row"].max() + 1
n_items = df_all["col"].max() + 1

# 初始化存储索引的列表
train_indices = []
val_indices = []

# 按用户分组并处理
np.random.seed(42)
for user_id, group in tqdm(df_all.groupby("row"), desc="Splitting users"):
    indices = group.index.values
    if len(indices) >= 2:  # 至少有2个交互才进行划分
        np.random.shuffle(indices)
        split_point = int(0.8 * len(indices))
        if split_point == 0:
            split_point = 1  # 确保训练集至少有一个

        train_indices.extend(indices[:split_point])
        val_indices.extend(indices[split_point:])
    else:
        # 交互太少的用户全部留在训练集
        train_indices.extend(indices)

# 根据索引创建子集
df_train = df_all.loc[train_indices]
df_val = df_all.loc[val_indices]

# 构建 URM
URM_train = csr_matrix(
    (np.ones(len(df_train)), (df_train["row"], df_train["col"])),
    shape=(n_users, n_items),
)
URM_validation = csr_matrix(
    (np.ones(len(df_val)), (df_val["row"], df_val["col"])), shape=(n_users, n_items)
)
URM_all = csr_matrix(
    (np.ones(len(df_all)), (df_all["row"], df_all["col"])), shape=(n_users, n_items)
)

evaluator_validation = EvaluatorHoldout(URM_validation, cutoff_list=[20])
# 1. 强制路径锁定 (tmp/Hybird)
save_folder = os.path.join(project_root, "tmp", "Hybird")
os.makedirs(save_folder, exist_ok=True)
backup_file = os.path.join(save_folder, "slim_temp.pkl")

# --- Step 2: SLIM 训练与强力备份 ---
if os.path.exists(backup_file) and os.path.getsize(backup_file) > 0:
    print(f"✅ 发现备份，秒级加载: {backup_file}")
    with open(backup_file, "rb") as f:
        slim = pickle.load(f)
else:
    print("⏳ 开始训练 SLIM (这次只要练完，绝对丢不了)...")
    slim = SLIMElasticNetRecommender(URM_train)
    slim.fit(topK=1000, l1_ratio=1e-4, alpha=0.01)
    # 强制物理落盘保护
    with open(backup_file, "wb") as f:
        pickle.dump(slim, f)
        f.flush()
        os.fsync(f.fileno())
    print(f"💾 备份已安全写入硬盘: {backup_file}")

# 2. 训练 EASE 和 P3alpha (很快)
ease = EASE_R_Recommender(URM_train)
ease.fit(l2_norm=1420)

# 使用你刚才跑出来的最佳参数！！
print("正在训练 RP3beta (使用最优参数)...")
rp3b = RP3betaRecommender(URM_train)
rp3b.fit(topK=50, alpha=1.2, beta=0.362458, normalize_similarity=True)

# --- Step 3: 启动贝叶斯搜索 (修复报错) ---
print("\n[Step 3] 启动权重搜索...")
recommender_input_args = SearchInputRecommenderArgs(
    CONSTRUCTOR_POSITIONAL_ARGS=[URM_train, [ease, slim, rp3b]],
    FIT_POSITIONAL_ARGS=[],
    FIT_KEYWORD_ARGS={},
)

parameterSearch = SearchBayesianSkopt(
    ScoresHybridRecommender, evaluator_validation=evaluator_validation
)

space_dict = {
    "weight_slim": Real(low=0.1, high=6.0, prior="uniform"),
    "weight_rp3b": Real(low=0.1, high=4.0, prior="uniform"),
}

# ！！！ 修复点：显式传递 n_random_starts ！！！
parameterSearch.search(
    recommender_input_args,
    hyperparameter_search_space=space_dict,
    metric_to_optimize="RECALL",
    cutoff_to_optimize=20,
    n_cases=30,
    n_random_starts=15,  # <--- 加上这个，报错就没了！
    output_folder_path="result_experiments/",
    output_file_name_root="Hybrid_Beta",
    save_model="no",
)

# --- Step 4 & 5: 全量生产 (RP3beta 版) ---
best_params = parameterSearch.metadata_dict["hyperparameters_best"]
print(f"最优权重: {best_params}")

print("\n[Step 5] 全量重训...")
ease_final = EASE_R_Recommender(URM_all)
ease_final.fit(l2_norm=1420)
slim_final = SLIMElasticNetRecommender(URM_all)
slim_final.fit(topK=1000, l1_ratio=1e-4, alpha=0.01)
rp3b_final = RP3betaRecommender(URM_all)
rp3b_final.fit(topK=50, alpha=1.2, beta=0.362458, normalize_similarity=True)

final_recommender = ScoresHybridRecommender(
    URM_all, [ease_final, slim_final, rp3b_final]
)
final_recommender.fit(**best_params)

# 生成预测
df_target = pd.read_csv(os.path.join(project_root, "data/data_target_users_test.csv"))
target_ids = df_target["user_id"].values
results = []
for uid in tqdm(target_ids, desc="Generating recommendations"):
    items = final_recommender.recommend(uid, cutoff=20, remove_seen_flag=True)
    results.append(" ".join(map(str, items)))

# 保存
submission = pd.DataFrame({"user_id": target_ids, "item_list": results})
filename = (
    f"submission_hybrid_user_split_{datetime.datetime.now().strftime('%m%d_%H%M')}.csv"
)
submission.to_csv(os.path.join(project_root, f"data/{filename}"), index=False)
print(f"✅ 完成！文件已保存至: data/{filename}")
