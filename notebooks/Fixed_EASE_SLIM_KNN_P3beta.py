# # notebooks\Fixed_EASE_SLIM_KNN_P3beta.py
# # 算法内部参数	完全固定 (Fixed)	EASE (l2=221), SLIM (topK=1000), RP3b (a=1.2, b=0.36), ItemKNN (shrink=100) 在搜索阶段不会改变。算法权重动态优化 (Optimized)

# import sys, os, gc, datetime, pickle, logging
# import numpy as np
# import pandas as pd
# from scipy.sparse import csr_matrix
# from tqdm import tqdm

# # 1. 环境配置
# current_dir = os.path.dirname(os.path.abspath(__file__))
# project_root = os.path.abspath(os.path.join(current_dir, ".."))
# sys.path.append(project_root)

# os.makedirs(os.path.join(project_root, "result_experiments"), exist_ok=True)
# os.makedirs(os.path.join(project_root, "data/output_data"), exist_ok=True)

# # 日志配置（强制 UTF-8 避免 Windows 报错）
# logging.basicConfig(
#     level=logging.INFO,
#     format="%(asctime)s [%(levelname)s] %(message)s",
#     handlers=[logging.StreamHandler(sys.stdout)],
# )
# logger = logging.getLogger(__name__)

# from Recommenders.BaseRecommender import BaseRecommender
# from HyperparameterTuning.SearchBayesianSkopt import SearchBayesianSkopt
# from HyperparameterTuning.SearchAbstractClass import SearchInputRecommenderArgs
# from skopt.space import Real
# from Evaluation.Evaluator import EvaluatorHoldout

# # 算法类
# from Recommenders.EASE_R.EASE_R_Recommender import EASE_R_Recommender
# from Recommenders.SLIM.SLIMElasticNetRecommender import SLIMElasticNetRecommender
# from Recommenders.GraphBased.RP3betaRecommender import RP3betaRecommender
# from Recommenders.KNN.ItemKNNCFRecommender import ItemKNNCFRecommender


# # ======================================================
# # 融合容器类 (支持 4 个模型)
# # ======================================================
# class ScoresHybridRecommender(BaseRecommender):
#     RECOMMENDER_NAME = "ScoresHybridRecommender"

#     def __init__(self, URM_train, trained_recommenders, verbose=True):
#         super(ScoresHybridRecommender, self).__init__(URM_train)
#         self.URM_train = URM_train
#         self.trained_recommenders = trained_recommenders
#         self.verbose = verbose

#     def fit(self, weight_slim=0.6, weight_rp3b=0.3, weight_knn=0.2):
#         self.w_ease = 1.0
#         self.w_slim = weight_slim
#         self.w_rp3b = weight_rp3b
#         self.w_knn = weight_knn

#     def _compute_item_score(self, user_id_array, items_to_compute=None):
#         # 提取各个模型的分数
#         res_ease = self.trained_recommenders[0]._compute_item_score(
#             user_id_array, items_to_compute
#         )
#         res_slim = self.trained_recommenders[1]._compute_item_score(
#             user_id_array, items_to_compute
#         )
#         res_rp3b = self.trained_recommenders[2]._compute_item_score(
#             user_id_array, items_to_compute
#         )
#         res_knn = self.trained_recommenders[3]._compute_item_score(
#             user_id_array, items_to_compute
#         )

#         def norm(s):
#             s_min = s.min(axis=1, keepdims=True)
#             s_max = s.max(axis=1, keepdims=True)
#             return (s - s_min) / (s_max - s_min + 1e-9)

#         # 加权融合归一化后的分数
#         return (
#             (self.w_ease * norm(res_ease))
#             + (self.w_slim * norm(res_slim))
#             + (self.w_rp3b * norm(res_rp3b))
#             + (self.w_knn * norm(res_knn))
#         )


# # ======================================================
# # 主流程
# # ======================================================

# # --- Step 1: 数据准备 ---
# logger.info("Step 1: 正在进行数据划分...")
# df_all = pd.read_csv(os.path.join(project_root, "data/data_train.csv"))
# n_users, n_items = df_all["row"].max() + 1, df_all["col"].max() + 1

# np.random.seed(42)
# # (此处省略你已有的 groupby 划分逻辑，保持不变)
# train_indices, val_indices = [], []
# for _, group in df_all.groupby("row"):
#     indices = group.index.values
#     if len(indices) >= 2:
#         np.random.shuffle(indices)
#         split_point = max(1, int(0.8 * len(indices)))
#         train_indices.extend(indices[:split_point])
#         val_indices.extend(indices[split_point:])
#     else:
#         train_indices.extend(indices)

# URM_train = csr_matrix(
#     (
#         np.ones(len(train_indices)),
#         (df_all.loc[train_indices, "row"], df_all.loc[train_indices, "col"]),
#     ),
#     shape=(n_users, n_items),
# )
# URM_validation = csr_matrix(
#     (
#         np.ones(len(val_indices)),
#         (df_all.loc[val_indices, "row"], df_all.loc[val_indices, "col"]),
#     ),
#     shape=(n_users, n_items),
# )
# URM_all = csr_matrix(
#     (np.ones(len(df_all)), (df_all["row"], df_all["col"])), shape=(n_users, n_items)
# )

# eval_val = EvaluatorHoldout(URM_validation, cutoff_list=[20])

# # --- Step 2: 预训练 4 个子模型 ---
# logger.info("Step 2: 预训练子模型 (SLIM/EASE/RP3b/KNN)...")
# # SLIM 缓存逻辑
# save_folder = os.path.join(project_root, "tmp", "Hybrid")
# os.makedirs(save_folder, exist_ok=True)
# backup_file = os.path.join(save_folder, "slim_temp.pkl")

# if os.path.exists(backup_file):
#     logger.info("加载 SLIM 备份...")
#     with open(backup_file, "rb") as f:
#         slim = pickle.load(f)
# else:
#     logger.info("训练 SLIM (可能需要较长时间)...")
#     slim = SLIMElasticNetRecommender(URM_train)
#     slim.fit(topK=1113, l1_ratio=1.17e-5, alpha=0.00145)
#     with open(backup_file, "wb") as f:
#         pickle.dump(slim, f)

# # 训练其他三个
# ease = EASE_R_Recommender(URM_train)
# ease.fit(l2_norm=366, topK=480)

# rp3b = RP3betaRecommender(URM_train)
# rp3b.fit(topK=31, alpha=1.317, beta=0.3845, normalize_similarity=True)

# knn = ItemKNNCFRecommender(URM_train)
# knn.fit(topK=1040, shrink=1, feature_weighting="TF-IDF")  # 固定参数

# # --- Step 3: 权重搜索 ---
# logger.info("Step 3: 启动权重贝叶斯搜索...")
# search_args = SearchInputRecommenderArgs(
#     CONSTRUCTOR_POSITIONAL_ARGS=[URM_train, [ease, slim, rp3b, knn]],  # 传入 4 个模型
#     CONSTRUCTOR_KEYWORD_ARGS={"verbose": False},
#     FIT_POSITIONAL_ARGS=[],
#     FIT_KEYWORD_ARGS={},  # 确保 fit 不接收 verbose
# )

# parameterSearch = SearchBayesianSkopt(
#     ScoresHybridRecommender, evaluator_validation=eval_val
# )
# space_dict = {
#     "weight_slim": Real(0.1, 8.0),
#     "weight_rp3b": Real(0.1, 5.0),
#     "weight_knn": Real(0.01, 3.0),
# }

# parameterSearch.search(
#     search_args,
#     hyperparameter_search_space=space_dict,
#     n_cases=35,
#     n_random_starts=12,
#     output_folder_path="result_experiments/",
#     output_file_name_root="Hybrid_Four_Models",
#     metric_to_optimize="RECALL",
#     cutoff_to_optimize=20,
#     save_model="no",
# )

# # --- Step 4 & 5: 全量生产 ---
# best_params = parameterSearch.metadata_dict["hyperparameters_best"]
# logger.info(f"最佳权重: {best_params}")

# # 全量数据预训练
# logger.info("Step 5: 全量重训...")
# # (这里建议为了速度，如果 SLIM 全量也慢，也可以考虑全量阶段的逻辑简化)
# ease_f = EASE_R_Recommender(URM_all)
# ease_f.fit(l2_norm=366, topK=480)
# slim_f = SLIMElasticNetRecommender(URM_all)
# slim_f.fit(topK=1113, l1_ratio=1.17e-5, alpha=0.00145)
# rp3b_f = RP3betaRecommender(URM_all)
# rp3b_f.fit(topK=31, alpha=1.317, beta=0.3845, normalize_similarity=True)
# knn_f = ItemKNNCFRecommender(URM_all)
# knn_f.fit(topK=1040, shrink=1, feature_weighting="TF-IDF")

# final_rec = ScoresHybridRecommender(URM_all, [ease_f, slim_f, rp3b_f, knn_f])
# final_rec.fit(**best_params)

# # 预测与导出 (保持你原来的逻辑)
# target_ids = pd.read_csv(os.path.join(project_root, "data/data_target_users_test.csv"))[
#     "user_id"
# ].values
# recs = []
# for uid in tqdm(target_ids, desc="Final Predicting"):
#     items = final_rec.recommend(uid, cutoff=20)
#     recs.append(" ".join(map(str, items)))

# pd.DataFrame({"user_id": target_ids, "item_list": recs}).to_csv(
#     os.path.join(
#         project_root,
#         f"data/output_data/submission_4model_{datetime.datetime.now().strftime('%m%d_%H%M')}.csv",
#     ),
#     index=False,
# )


# notebooks\Fixed_EASE_SLIM_KNN_P3beta_Optimized.py
import sys, os, gc, datetime, pickle, logging
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from tqdm import tqdm

# 1. 环境配置与路径初始化
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
sys.path.append(project_root)

# 确保必要目录存在
os.makedirs(os.path.join(project_root, "result_experiments"), exist_ok=True)
os.makedirs(os.path.join(project_root, "data/output_data"), exist_ok=True)
os.makedirs(os.path.join(project_root, "tmp/Fixed"), exist_ok=True)
log_dir = os.path.join(project_root, "log/4_Model")
os.makedirs(log_dir, exist_ok=True)

# 2. 强化日志配置 (同时输出到屏幕和文件)
timestamp = datetime.datetime.now().strftime("%m%d_%H%M")
log_file = os.path.join(log_dir, f"Search_4Model_{timestamp}.log")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(log_file, encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)
logger.info(f"日志系统启动，保存路径: {log_file}")

# 导入推荐系统组件
from Recommenders.BaseRecommender import BaseRecommender
from HyperparameterTuning.SearchBayesianSkopt import SearchBayesianSkopt
from HyperparameterTuning.SearchAbstractClass import SearchInputRecommenderArgs
from skopt.space import Real
from Evaluation.Evaluator import EvaluatorHoldout
from Recommenders.EASE_R.EASE_R_Recommender import EASE_R_Recommender
from Recommenders.SLIM.SLIMElasticNetRecommender import SLIMElasticNetRecommender
from Recommenders.GraphBased.RP3betaRecommender import RP3betaRecommender
from Recommenders.KNN.ItemKNNCFRecommender import ItemKNNCFRecommender


# ======================================================
# 融合容器类 (固定 EASE 权重为 1)
# ======================================================
class ScoresHybridRecommender(BaseRecommender):
    RECOMMENDER_NAME = "ScoresHybridRecommender"

    def __init__(self, URM_train, trained_recommenders, verbose=True):
        super(ScoresHybridRecommender, self).__init__(URM_train)
        self.trained_recommenders = trained_recommenders

    def fit(self, weight_slim=2.6, weight_rp3b=0.3, weight_knn=0.3):
        self.w_ease = 1.0
        self.w_slim = weight_slim
        self.w_rp3b = weight_rp3b
        self.w_knn = weight_knn

    def _compute_item_score(self, user_id_array, items_to_compute=None):
        scores = []
        for rec in self.trained_recommenders:
            s = rec._compute_item_score(user_id_array, items_to_compute)
            # 归一化处理
            s_min, s_max = s.min(axis=1, keepdims=True), s.max(axis=1, keepdims=True)
            scores.append((s - s_min) / (s_max - s_min + 1e-9))

        return (
            self.w_ease * scores[0]
            + self.w_slim * scores[1]
            + self.w_rp3b * scores[2]
            + self.w_knn * scores[3]
        )


# ======================================================
# 主流程
# ======================================================

# --- Step 1: 数据准备 ---
logger.info("Step 1: 正在加载并划分数据...")
df_all = pd.read_csv(os.path.join(project_root, "data/data_train.csv"))
n_users, n_items = df_all["row"].max() + 1, df_all["col"].max() + 1

# 数据划分逻辑 (保持你原有的逻辑)
np.random.seed(42)
train_indices, val_indices = [], []
for _, group in df_all.groupby("row"):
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

# --- Step 2: 模型加载与缓存逻辑 (核心优化) ---
logger.info("Step 2: 准备验证集子模型...")
cache_dir = os.path.join(project_root, "tmp/Fixed")
# slim_val_path = os.path.join(cache_dir, "slim_val_fixed.pkl")
slim_val_path = os.path.join(cache_dir, "slim_val_fixed02.pkl")

# 2.1 加载或训练 SLIM
if os.path.exists(slim_val_path):
    logger.info(f"[LOAD] 发现 SLIM 验证集缓存: {slim_val_path}")
    with open(slim_val_path, "rb") as f:
        slim = pickle.load(f)
else:
    logger.info("[TRAIN] 缓存未找到，开始训练 SLIM (Val)...")
    slim = SLIMElasticNetRecommender(URM_train)
    # slim.fit(topK=1113, l1_ratio=1.17e-5, alpha=0.00145)
    slim.fit(topK=701, l1_ratio=0.003115, alpha=0.0034822)
    with open(slim_val_path, "wb") as f:
        pickle.dump(slim, f)
    logger.info(f"[SAVE] SLIM 验证集模型已存至: {slim_val_path}")

# 2.2 快速训练其他模型
ease = EASE_R_Recommender(URM_train)
ease.fit(l2_norm=366, topK=480)
rp3b = RP3betaRecommender(URM_train)
rp3b.fit(topK=31, alpha=1.317, beta=0.3845)
knn = ItemKNNCFRecommender(URM_train)
knn.fit(topK=1040, shrink=1, feature_weighting="TF-IDF")

# --- Step 3: 权重贝叶斯搜索 ---
logger.info("Step 3: 启动权重搜索...")
search_args = SearchInputRecommenderArgs(
    CONSTRUCTOR_POSITIONAL_ARGS=[URM_train, [ease, slim, rp3b, knn]],
    CONSTRUCTOR_KEYWORD_ARGS={"verbose": False},
    FIT_POSITIONAL_ARGS=[],
    FIT_KEYWORD_ARGS={},
)

parameterSearch = SearchBayesianSkopt(
    ScoresHybridRecommender, evaluator_validation=eval_val
)
# 修正：根据之前撞墙的经验，调高 SLIM 的上限到 15.0
space_dict = {
    "weight_slim": Real(1.0, 15.0),
    "weight_rp3b": Real(0.01, 5.0),
    "weight_knn": Real(0, 0.000001),
}

parameterSearch.search(
    search_args,
    hyperparameter_search_space=space_dict,
    n_cases=34,
    n_random_starts=10,
    output_folder_path="result_experiments/",
    output_file_name_root=f"Hybrid_4Model_{timestamp}",
    metric_to_optimize="RECALL",
    cutoff_to_optimize=20,
    save_model="no",
)

# --- Step 4 & 5: 全量训练与持久化 ---
best_params = parameterSearch.metadata_dict["hyperparameters_best"]
logger.info(f"搜索完成！最佳权重: {best_params}")

logger.info("Step 5: 开始全量重训与持久化...")
slim_full_path = os.path.join(cache_dir, "slim_full_fixed.pkl")

# 加载或训练全量 SLIM
if os.path.exists(slim_full_path):
    logger.info(f"[LOAD] 发现 SLIM 全量缓存: {slim_full_path}")
    with open(slim_full_path, "rb") as f:
        slim_f = pickle.load(f)
else:
    logger.info("[TRAIN] 开始训练全量 SLIM (Full)...")
    slim_f = SLIMElasticNetRecommender(URM_all)
    # slim_f.fit(topK=1113, l1_ratio=1.17e-5, alpha=0.00145)
    slim_f.fit(topK=701, l1_ratio=0.003115, alpha=0.0034822)
    with open(slim_full_path, "wb") as f:
        pickle.dump(slim_f, f)
    logger.info(f"[SAVE] SLIM 全量模型已存至: {slim_full_path}")

# 其他全量模型
ease_f = EASE_R_Recommender(URM_all)
ease_f.fit(l2_norm=366, topK=480)
rp3b_f = RP3betaRecommender(URM_all)
# rp3b_f.fit(topK=31, alpha=1.317, beta=0.3845)
rp3b_f.fit(topK=31, alpha=1.317, beta=0.5845)
knn_f = ItemKNNCFRecommender(URM_all)
knn_f.fit(topK=1040, shrink=1, feature_weighting="TF-IDF")

# 最终预测
final_rec = ScoresHybridRecommender(URM_all, [ease_f, slim_f, rp3b_f, knn_f])
final_rec.fit(**best_params)

# 生成提交文件
target_ids = pd.read_csv(os.path.join(project_root, "data/data_target_users_test.csv"))[
    "user_id"
].values
submission = []
for uid in tqdm(target_ids, desc="Final Predicting"):
    items = final_rec.recommend(uid, cutoff=20)
    submission.append([uid, " ".join(map(str, items))])

sub_path = os.path.join(
    project_root, f"data/output_data/submission_4model_{timestamp}.csv"
)
pd.DataFrame(submission, columns=["user_id", "item_list"]).to_csv(sub_path, index=False)
logger.info(f"4model任务圆满完成-提交文件: {sub_path}")
