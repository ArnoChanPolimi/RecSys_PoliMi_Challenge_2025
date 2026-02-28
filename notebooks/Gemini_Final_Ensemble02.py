# # notebooks\Gemini_Final_Ensemble02.py
# import sys, os, gc, datetime
# import pickle
# import numpy as np
# import pandas as pd
# from scipy.sparse import csr_matrix
# from tqdm import tqdm

# # 1. 环境配置
# current_dir = os.path.dirname(os.path.abspath(__file__))
# project_root = os.path.abspath(os.path.join(current_dir, ".."))
# sys.path.append(project_root)

# from Recommenders.BaseRecommender import BaseRecommender
# from HyperparameterTuning.SearchBayesianSkopt import SearchBayesianSkopt
# from HyperparameterTuning.SearchAbstractClass import SearchInputRecommenderArgs
# from skopt.space import Real
# from Evaluation.Evaluator import EvaluatorHoldout

# # 导入算法类
# from Recommenders.EASE_R.EASE_R_Recommender import EASE_R_Recommender
# from Recommenders.SLIM.SLIMElasticNetRecommender import SLIMElasticNetRecommender
# from Recommenders.GraphBased.P3alphaRecommender import P3alphaRecommender
# from Recommenders.GraphBased.RP3betaRecommender import (
#     RP3betaRecommender,
# )  # <-- 换成 Beta


# # ======================================================
# # 定义融合容器类
# # ======================================================
# # ======================================================
# # 定义融合容器类 (RP3beta 版)
# # ======================================================
# class ScoresHybridRecommender(BaseRecommender):
#     RECOMMENDER_NAME = "ScoresHybridRecommender"

#     def __init__(self, URM_train, trained_recommenders):
#         super(ScoresHybridRecommender, self).__init__(URM_train)
#         self.trained_recommenders = trained_recommenders

#     def fit(self, weight_slim=0.6, weight_rp3b=0.3):  # <-- 这里的参数名跟着改
#         self.w_ease = 1.0
#         self.w_slim = weight_slim
#         self.w_rp3b = weight_rp3b

#     def _compute_item_score(self, user_id_array, items_to_compute=None):
#         res_ease = self.trained_recommenders[0]._compute_item_score(
#             user_id_array, items_to_compute
#         )
#         res_slim = self.trained_recommenders[1]._compute_item_score(
#             user_id_array, items_to_compute
#         )
#         res_rp3b = self.trained_recommenders[2]._compute_item_score(
#             user_id_array, items_to_compute
#         )

#         def norm(s):
#             s_min = s.min(axis=1, keepdims=True)
#             s_max = s.max(axis=1, keepdims=True)
#             return (s - s_min) / (s_max - s_min + 1e-9)

#         return (
#             (self.w_ease * norm(res_ease))
#             + (self.w_slim * norm(res_slim))
#             + (self.w_rp3b * norm(res_rp3b))
#         )


# # ======================================================
# # 主流程：手动【按用户】划分数据并执行
# # ======================================================

# # --- Step 1: 按用户手动划分数据 (80% / 20%) ---
# print("\n[Step 1] 正在按用户 (User-based) 划分训练集和验证集...")
# df_all = pd.read_csv(os.path.join(project_root, "data/data_train.csv"))
# n_users = df_all["row"].max() + 1
# n_items = df_all["col"].max() + 1

# # 初始化存储索引的列表
# train_indices = []
# val_indices = []

# # 按用户分组并处理
# np.random.seed(42)
# for user_id, group in tqdm(df_all.groupby("row"), desc="Splitting users"):
#     indices = group.index.values
#     if len(indices) >= 2:  # 至少有2个交互才进行划分
#         np.random.shuffle(indices)
#         split_point = int(0.8 * len(indices))
#         if split_point == 0:
#             split_point = 1  # 确保训练集至少有一个

#         train_indices.extend(indices[:split_point])
#         val_indices.extend(indices[split_point:])
#     else:
#         # 交互太少的用户全部留在训练集
#         train_indices.extend(indices)

# # 根据索引创建子集
# df_train = df_all.loc[train_indices]
# df_val = df_all.loc[val_indices]

# # 构建 URM
# URM_train = csr_matrix(
#     (np.ones(len(df_train)), (df_train["row"], df_train["col"])),
#     shape=(n_users, n_items),
# )
# URM_validation = csr_matrix(
#     (np.ones(len(df_val)), (df_val["row"], df_val["col"])), shape=(n_users, n_items)
# )
# URM_all = csr_matrix(
#     (np.ones(len(df_all)), (df_all["row"], df_all["col"])), shape=(n_users, n_items)
# )

# evaluator_validation = EvaluatorHoldout(URM_validation, cutoff_list=[20])
# # 1. 强制路径锁定 (tmp/Hybird)
# save_folder = os.path.join(project_root, "tmp", "Hybird")
# os.makedirs(save_folder, exist_ok=True)
# backup_file = os.path.join(save_folder, "slim_temp.pkl")

# # --- Step 2: SLIM 训练与强力备份 ---
# if os.path.exists(backup_file) and os.path.getsize(backup_file) > 0:
#     print(f"✅ 发现备份，秒级加载: {backup_file}")
#     with open(backup_file, "rb") as f:
#         slim = pickle.load(f)
# else:
#     print("⏳ 开始训练 SLIM (这次只要练完，绝对丢不了)...")
#     slim = SLIMElasticNetRecommender(URM_train)
#     slim.fit(topK=1000, l1_ratio=1e-4, alpha=0.01)
#     # 强制物理落盘保护
#     with open(backup_file, "wb") as f:
#         pickle.dump(slim, f)
#         f.flush()
#         os.fsync(f.fileno())
#     print(f"💾 备份已安全写入硬盘: {backup_file}")

# # 2. 训练 EASE 和 P3alpha (很快)
# ease = EASE_R_Recommender(URM_train)
# ease.fit(l2_norm=221, topK=2734)  # 替换原来的 1420

# # 使用你刚才跑出来的最佳参数！！
# print("正在训练 RP3beta (使用最优参数)...")
# rp3b = RP3betaRecommender(URM_train)
# rp3b.fit(topK=50, alpha=1.2, beta=0.362458, normalize_similarity=True)

# # --- Step 3: 启动贝叶斯搜索 (修复报错) ---
# print("\n[Step 3] 启动权重搜索...")
# recommender_input_args = SearchInputRecommenderArgs(
#     CONSTRUCTOR_POSITIONAL_ARGS=[URM_train, [ease, slim, rp3b]],
#     FIT_POSITIONAL_ARGS=[],
#     FIT_KEYWORD_ARGS={},
# )

# parameterSearch = SearchBayesianSkopt(
#     ScoresHybridRecommender, evaluator_validation=evaluator_validation
# )

# space_dict = {
#     "weight_slim": Real(low=0.1, high=2.0, prior="uniform"),
#     "weight_rp3b": Real(low=0.1, high=2.0, prior="uniform"),
# }

# # ！！！ 修复点：显式传递 n_random_starts ！！！
# parameterSearch.search(
#     recommender_input_args,
#     hyperparameter_search_space=space_dict,
#     metric_to_optimize="RECALL",
#     cutoff_to_optimize=20,
#     n_cases=30,
#     n_random_starts=10,  # <--- 加上这个，报错就没了！
#     output_folder_path="result_experiments/",
#     output_file_name_root="Hybrid_Beta",
#     save_model="no",
# )

# # --- Step 4 & 5: 全量生产 (RP3beta 版) ---
# best_params = parameterSearch.metadata_dict["hyperparameters_best"]
# print(f"最优权重: {best_params}")

# print("\n[Step 5] 全量重训...")
# ease_final = EASE_R_Recommender(URM_all)
# ease_final.fit(l2_norm=221, topK=2734)
# slim_final = SLIMElasticNetRecommender(URM_all)
# slim_final.fit(topK=1000, l1_ratio=1e-4, alpha=0.01)
# rp3b_final = RP3betaRecommender(URM_all)
# rp3b_final.fit(topK=50, alpha=1.2, beta=0.362458, normalize_similarity=True)

# final_recommender = ScoresHybridRecommender(
#     URM_all, [ease_final, slim_final, rp3b_final]
# )
# final_recommender.fit(**best_params)

# # 生成预测
# df_target = pd.read_csv(os.path.join(project_root, "data/data_target_users_test.csv"))
# target_ids = df_target["user_id"].values
# results = []
# for uid in tqdm(target_ids, desc="Generating recommendations"):
#     items = final_recommender.recommend(uid, cutoff=20, remove_seen_flag=True)
#     results.append(" ".join(map(str, items)))

# # 保存
# submission = pd.DataFrame({"user_id": target_ids, "item_list": results})
# filename = (
#     f"submission_hybrid_user_split_{datetime.datetime.now().strftime('%m%d_%H%M')}.csv"
# )
# submission.to_csv(os.path.join(project_root, f"data/{filename}"), index=False)
# print(f"✅ 完成！文件已保存至: data/{filename}")


# notebooks\Gemini_Final_Ensemble02_Optimized.py 固定算法参数，调整权重
import sys, os, gc, datetime, pickle, logging
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from tqdm import tqdm

# 1. 环境配置与日志初始化
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
sys.path.append(project_root)

# 创建必要的目录
os.makedirs(os.path.join(project_root, "result_experiments"), exist_ok=True)
os.makedirs(os.path.join(project_root, "data/output_data"), exist_ok=True)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

from Recommenders.BaseRecommender import BaseRecommender
from HyperparameterTuning.SearchBayesianSkopt import SearchBayesianSkopt
from HyperparameterTuning.SearchAbstractClass import SearchInputRecommenderArgs
from skopt.space import Real
from Evaluation.Evaluator import EvaluatorHoldout

# 算法类
from Recommenders.EASE_R.EASE_R_Recommender import EASE_R_Recommender
from Recommenders.SLIM.SLIMElasticNetRecommender import SLIMElasticNetRecommender
from Recommenders.GraphBased.RP3betaRecommender import RP3betaRecommender


# ======================================================
# 融合容器类
# ======================================================
class ScoresHybridRecommender(BaseRecommender):
    RECOMMENDER_NAME = "ScoresHybridRecommender"

    def __init__(self, URM_train, trained_recommenders):
        super(ScoresHybridRecommender, self).__init__(URM_train)
        self.trained_recommenders = trained_recommenders

    def fit(self, weight_slim=0.6, weight_rp3b=0.3):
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
# 主流程
# ======================================================

# --- Step 1: 数据准备 ---
logger.info("正在进行 User-based 数据划分...")
df_all = pd.read_csv(os.path.join(project_root, "data/data_train.csv"))
n_users, n_items = df_all["row"].max() + 1, df_all["col"].max() + 1

np.random.seed(42)
train_indices, val_indices = [], []
for _, group in tqdm(df_all.groupby("row"), desc="Splitting users"):
    indices = group.index.values
    if len(indices) >= 2:
        np.random.shuffle(indices)
        split_point = max(1, int(0.8 * len(indices)))
        train_indices.extend(indices[:split_point])
        val_indices.extend(indices[split_point:])
    else:
        train_indices.extend(indices)

URM_train = csr_matrix(
    (
        np.ones(len(train_indices)),
        (df_all.loc[train_indices, "row"], df_all.loc[train_indices, "col"]),
    ),
    shape=(n_users, n_items),
)
URM_validation = csr_matrix(
    (
        np.ones(len(val_indices)),
        (df_all.loc[val_indices, "row"], df_all.loc[val_indices, "col"]),
    ),
    shape=(n_users, n_items),
)
URM_all = csr_matrix(
    (np.ones(len(df_all)), (df_all["row"], df_all["col"])), shape=(n_users, n_items)
)

eval_val = EvaluatorHoldout(URM_validation, cutoff_list=[20])

# --- Step 2: 预训练子模型 (含备份机制) ---
save_folder = os.path.join(project_root, "tmp", "Hybird")
os.makedirs(save_folder, exist_ok=True)
backup_file = os.path.join(save_folder, "slim_temp.pkl")

# 1. SLIM
if os.path.exists(backup_file):
    logger.info("发现 SLIM 备份，正在加载...")
    with open(backup_file, "rb") as f:
        slim = pickle.load(f)
else:
    logger.info("训练 SLIM (ElasticNet)...")
    slim = SLIMElasticNetRecommender(URM_train)
    slim.fit(topK=407, l1_ratio=0.117e-4, alpha=0.00144951)
    with open(backup_file, "wb") as f:
        pickle.dump(slim, f)

# 2. EASE & RP3beta
logger.info("⏳ 训练 EASE 和 RP3beta...")
ease = EASE_R_Recommender(URM_train)
ease.fit(l2_norm=366, topK=480)

rp3b = RP3betaRecommender(URM_train)
rp3b.fit(topK=31, alpha=1.32, beta=0.38458, normalize_similarity=True)

# --- Step 3: 权重搜索 ---
logger.info("启动权重贝叶斯搜索...")
search_args = SearchInputRecommenderArgs(
    CONSTRUCTOR_POSITIONAL_ARGS=[URM_train, [ease, slim, rp3b]],
    FIT_POSITIONAL_ARGS=[],
)

parameterSearch = SearchBayesianSkopt(
    ScoresHybridRecommender, evaluator_validation=eval_val
)
space_dict = {
    "weight_slim": Real(low=0.1, high=8.0),
    "weight_rp3b": Real(low=0.1, high=4.0),
}

parameterSearch.search(
    search_args,
    hyperparameter_search_space=space_dict,
    metric_to_optimize="RECALL",
    cutoff_to_optimize=20,
    n_cases=30,
    n_random_starts=15,
    output_folder_path="result_experiments/",
    output_file_name_root="Hybrid_Beta_Final",
    save_model="no",
)

# --- Step 4: 结果记录与保存 ---
best_params = parameterSearch.metadata_dict["hyperparameters_best"]
best_recall = parameterSearch.metadata_dict["result_on_validation_best"]["RECALL"]

logger.info(f"搜索完成! 最佳权重: {best_params}, Recall@20: {best_recall:.5f}")

# 物理存档
report_path = os.path.join(project_root, "result_experiments/Best_Strategy_Report.txt")
with open(report_path, "w") as f:
    f.write(f"Execution Time: {datetime.datetime.now()}\n")
    f.write(f"Best Recall@20: {best_recall}\n")
    f.write(f"Best Weights: {best_params}\n")
    f.write(f"Base Parameters: EASE(l2=221), SLIM(topK=1000), RP3b(a=1.2, b=0.36)\n")

# --- Step 5: 全量生产 ---
logger.info("全量重训 (Using URM_all)...")
ease_f = EASE_R_Recommender(URM_all)
ease_f.fit(l2_norm=221, topK=2734)
slim_f = SLIMElasticNetRecommender(URM_all)
slim_f.fit(topK=1000, l1_ratio=1e-4, alpha=0.01)
rp3b_f = RP3betaRecommender(URM_all)
rp3b_f.fit(topK=50, alpha=1.2, beta=0.362458, normalize_similarity=True)

final_rec = ScoresHybridRecommender(URM_all, [ease_f, slim_f, rp3b_f])
final_rec.fit(**best_params)

# 预测
target_ids = pd.read_csv(os.path.join(project_root, "data/data_target_users_test.csv"))[
    "user_id"
].values
recs = []
for uid in tqdm(target_ids, desc="Final Predicting"):
    items = final_rec.recommend(uid, cutoff=20)
    recs.append(" ".join(map(str, items)))

out_name = f"submission_hybrid_{datetime.datetime.now().strftime('%m%d_%H%M')}.csv"
pd.DataFrame({"user_id": target_ids, "item_list": recs}).to_csv(
    os.path.join(project_root, f"data/output_data/{out_name}"), index=False
)
logger.info(
    f"Gemini_Final_Ensemble02.py完成！结果已保存至: data/output_data/{out_name}"
)
