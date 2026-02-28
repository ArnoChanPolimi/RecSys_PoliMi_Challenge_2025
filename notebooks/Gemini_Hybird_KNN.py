# # notebooks\Joint_Search_ItemKNN_Final.py notebooks\Gemini_Hybird_KNN.py
# import sys, os, gc, datetime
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
# from skopt.space import Real, Integer, Categorical
# from Evaluation.Evaluator import EvaluatorHoldout

# # 导入指定的算法类
# from Recommenders.EASE_R.EASE_R_Recommender import EASE_R_Recommender
# from Recommenders.KNN.ItemKNNCFRecommender import ItemKNNCFRecommender
# from Recommenders.GraphBased.RP3betaRecommender import RP3betaRecommender


# # ======================================================
# # 定义【全参数联合优化】融合容器类
# # ======================================================
# class JointHybridRecommender(BaseRecommender):
#     RECOMMENDER_NAME = "JointHybridRecommender"

#     def __init__(self, URM_train):
#         super(JointHybridRecommender, self).__init__(URM_train)
#         self.URM_train = URM_train

#     def fit(
#         self,
#         # EASE 参数
#         l2_norm=221,
#         topK_ease=2734,
#         # ItemKNN 参数
#         topK_knn=100,
#         shrink=100,
#         feature_weighting="none",
#         # RP3beta 参数
#         alpha=1.2,
#         beta=0.36,
#         topK_rp3b=50,
#         # 融合权重 (固定 EASE 为 1.0 作为基准)
#         weight_knn=0.6,
#         weight_rp3b=0.4,
#     ):

#         # 1. 训练 EASE (线性代数模型)
#         self.ease = EASE_R_Recommender(self.URM_train)
#         self.ease.fit(l2_norm=l2_norm, topK=int(topK_ease))

#         # 2. 训练 ItemKNN (相似度邻居模型 - 替代 SLIM)
#         self.knn = ItemKNNCFRecommender(self.URM_train)
#         self.knn.fit(
#             topK=int(topK_knn), shrink=shrink, feature_weighting=feature_weighting
#         )

#         # 3. 训练 RP3beta (图随机游走模型)
#         self.rp3b = RP3betaRecommender(self.URM_train)
#         self.rp3b.fit(
#             topK=int(topK_rp3b), alpha=alpha, beta=beta, normalize_similarity=True
#         )

#         self.w_ease = 1.0
#         self.w_knn = weight_knn
#         self.w_rp3b = weight_rp3b

#     def _compute_item_score(self, user_id_array, items_to_compute=None):
#         # 稳健的 Min-Max 归一化函数
#         def norm(s):
#             s_min = s.min(axis=1, keepdims=True)
#             s_max = s.max(axis=1, keepdims=True)
#             return (s - s_min) / (s_max - s_min + 1e-9)

#         score_ease = self.ease._compute_item_score(user_id_array, items_to_compute)
#         score_knn = self.knn._compute_item_score(user_id_array, items_to_compute)
#         score_rp3b = self.rp3b._compute_item_score(user_id_array, items_to_compute)

#         return (
#             (self.w_ease * norm(score_ease))
#             + (self.w_knn * norm(score_knn))
#             + (self.w_rp3b * norm(score_rp3b))
#         )


# # ======================================================
# # 2. 数据准备 (User-based Split)
# # ======================================================
# print("\n[Step 1] 正在按用户划分数据集...")
# df_all = pd.read_csv(os.path.join(project_root, "data/data_train.csv"))
# n_u, n_i = df_all["row"].max() + 1, df_all["col"].max() + 1

# np.random.seed(42)
# train_idx, val_idx = [], []
# for _, group in tqdm(df_all.groupby("row"), desc="Splitting"):
#     idx = group.index.values
#     if len(idx) >= 2:
#         np.random.shuffle(idx)
#         split = int(0.8 * len(idx))
#         train_idx.extend(idx[: max(1, split)])
#         val_idx.extend(idx[max(1, split) :])
#     else:
#         train_idx.extend(idx)

# URM_train = csr_matrix(
#     (
#         np.ones(len(train_idx)),
#         (df_all.loc[train_idx, "row"], df_all.loc[train_idx, "col"]),
#     ),
#     shape=(n_u, n_i),
# )
# URM_val = csr_matrix(
#     (np.ones(len(val_idx)), (df_all.loc[val_idx, "row"], df_all.loc[val_idx, "col"])),
#     shape=(n_u, n_i),
# )
# URM_all = csr_matrix(
#     (np.ones(len(df_all)), (df_all["row"], df_all["col"])), shape=(n_u, n_i)
# )

# evaluator_val = EvaluatorHoldout(URM_val, cutoff_list=[20])

# # ======================================================
# # 3. 贝叶斯搜索配置 (算法参数 + 权重)
# # ======================================================
# print("\n[Step 2] 启动全参数联合贝叶斯搜索...")
# search_args = SearchInputRecommenderArgs(
#     CONSTRUCTOR_POSITIONAL_ARGS=[URM_train],
#     FIT_POSITIONAL_ARGS=[],
#     FIT_KEYWORD_ARGS={},
# )

# parameterSearch = SearchBayesianSkopt(
#     JointHybridRecommender, evaluator_validation=evaluator_val
# )

# # 定义一个覆盖所有模型核心参数的搜索空间
# space_dict = {
#     # 融合权重
#     "weight_knn": Real(low=0.1, high=2.5, prior="uniform"),
#     "weight_rp3b": Real(low=0.1, high=2.5, prior="uniform"),
#     # EASE (根据你之前的日志微调范围)
#     "l2_norm": Real(low=100, high=800, prior="uniform"),
#     "topK_ease": Integer(low=500, high=4000),
#     # ItemKNN (替代 SLIM，探索其可能性)
#     "topK_knn": Integer(low=20, high=500),
#     "shrink": Integer(low=0, high=1000),
#     "feature_weighting": Categorical(["none", "BM25", "TF-IDF"]),
#     # RP3beta
#     "alpha": Real(low=0.5, high=1.5, prior="uniform"),
#     "beta": Real(low=0.1, high=0.8, prior="uniform"),
#     "topK_rp3b": Integer(low=10, high=300),
# }

# parameterSearch.search(
#     search_args,
#     hyperparameter_search_space=space_dict,
#     metric_to_optimize="RECALL",
#     cutoff_to_optimize=20,
#     n_cases=60,  # 建议至少跑60次，因为单次极快
#     n_random_starts=20,  # 前20次随机探索
#     output_folder_path="result_experiments/",
#     output_file_name_root="Joint_ItemKNN_Hybrid_Final",
#     save_model="no",
# )

# # ======================================================
# # 4. 全量训练与生成结果
# # ======================================================
# best_params = parameterSearch.metadata_dict["hyperparameters_best"]
# print(f"\n🏆 搜索完成！最优参数组合: {best_params}")

# print("\n[Step 3] 使用最优配置进行全量生产重训...")
# final_model = JointHybridRecommender(URM_all)
# final_model.fit(**best_params)

# # 生成提交文件
# target_users = pd.read_csv(
#     os.path.join(project_root, "data/data_target_users_test.csv")
# )["user_id"].values
# recs = []
# for uid in tqdm(target_users, desc="Generating recommendations"):
#     items = final_model.recommend(uid, cutoff=20, remove_seen_flag=True)
#     recs.append(" ".join(map(str, items)))

# ts = datetime.datetime.now().strftime("%m%d_%H%M")
# out_path = os.path.join(
#     project_root, f"data/output_data/Submission_Joint_ItemKNN_{ts}.csv"
# )
# pd.DataFrame({"user_id": target_users, "item_list": recs}).to_csv(out_path, index=False)

# print(f"\n✅ 任务圆满完成！预测文件已保存至: {out_path}")


# notebooks\Joint_Search_ItemKNN_Final.py
import sys, os, gc, datetime, logging
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from tqdm import tqdm

# 1. 环境配置
# ==========================
# Set project root to Python path
# ==========================
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
sys.path.append(project_root)

# 设置日志格式
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)
logger.info("\n[Step 1] 正在启动Joint_Search_ItemKNN_Final.py 启动...")

from Recommenders.BaseRecommender import BaseRecommender
from HyperparameterTuning.SearchBayesianSkopt import SearchBayesianSkopt
from HyperparameterTuning.SearchAbstractClass import SearchInputRecommenderArgs
from skopt.space import Real, Integer, Categorical
from Evaluation.Evaluator import EvaluatorHoldout

from Recommenders.EASE_R.EASE_R_Recommender import EASE_R_Recommender
from Recommenders.KNN.ItemKNNCFRecommender import ItemKNNCFRecommender
from Recommenders.GraphBased.RP3betaRecommender import RP3betaRecommender


# ======================================================
# 定义融合容器类
# ======================================================
class JointHybridRecommender(BaseRecommender):
    RECOMMENDER_NAME = "JointHybridRecommender"

    def __init__(self, URM_train, verbose=False):
        super(JointHybridRecommender, self).__init__(URM_train)
        self.URM_train = URM_train
        self.verbose = verbose

    def fit(
        self,
        l2_norm=221,
        topK_ease=2734,
        topK_knn=100,
        shrink=100,
        feature_weighting="none",
        alpha=1.2,
        beta=0.36,
        topK_rp3b=50,
        weight_knn=0.6,
        weight_rp3b=0.4,
    ):

        if self.verbose:
            logger.info("Fitting EASE...")
        self.ease = EASE_R_Recommender(self.URM_train)
        self.ease.fit(l2_norm=l2_norm, topK=int(topK_ease))

        if self.verbose:
            logger.info("Fitting ItemKNN...")
        self.knn = ItemKNNCFRecommender(self.URM_train)
        self.knn.fit(
            topK=int(topK_knn), shrink=shrink, feature_weighting=feature_weighting
        )

        if self.verbose:
            logger.info("Fitting RP3beta...")
        self.rp3b = RP3betaRecommender(self.URM_train)
        self.rp3b.fit(
            topK=int(topK_rp3b), alpha=alpha, beta=beta, normalize_similarity=True
        )

        self.w_ease, self.w_knn, self.w_rp3b = 1.0, weight_knn, weight_rp3b

    def _compute_item_score(self, user_id_array, items_to_compute=None):
        def norm(s):
            s_min = s.min(axis=1, keepdims=True)
            s_max = s.max(axis=1, keepdims=True)
            return (s - s_min) / (s_max - s_min + 1e-9)

        s_ease = self.ease._compute_item_score(user_id_array, items_to_compute)
        s_knn = self.knn._compute_item_score(user_id_array, items_to_compute)
        s_rp3b = self.rp3b._compute_item_score(user_id_array, items_to_compute)

        return (
            (self.w_ease * norm(s_ease))
            + (self.w_knn * norm(s_knn))
            + (self.w_rp3b * norm(s_rp3b))
        )


# ======================================================
# 2. 数据处理与划分
# ======================================================
logger.info("正在加载并划分数据 (User-based Split)...")
df_all = pd.read_csv(os.path.join(project_root, "data/data_train.csv"))
n_u, n_i = df_all["row"].max() + 1, df_all["col"].max() + 1

np.random.seed(42)
train_idx, val_idx = [], []
for _, group in tqdm(df_all.groupby("row"), desc="Data Splitting"):
    idx = group.index.values
    if len(idx) >= 2:
        np.random.shuffle(idx)
        split = int(0.8 * len(idx))
        train_idx.extend(idx[: max(1, split)])
        val_idx.extend(idx[max(1, split) :])
    else:
        train_idx.extend(idx)

URM_train = csr_matrix(
    (
        np.ones(len(train_idx)),
        (df_all.loc[train_idx, "row"], df_all.loc[train_idx, "col"]),
    ),
    shape=(n_u, n_i),
)
URM_val = csr_matrix(
    (np.ones(len(val_idx)), (df_all.loc[val_idx, "row"], df_all.loc[val_idx, "col"])),
    shape=(n_u, n_i),
)
URM_all = csr_matrix(
    (np.ones(len(df_all)), (df_all["row"], df_all["col"])), shape=(n_u, n_i)
)

evaluator_val = EvaluatorHoldout(URM_val, cutoff_list=[20])

# ======================================================
# 3. 贝叶斯搜索
# ======================================================
exp_path = os.path.join(project_root, "result_experiments/")
os.makedirs(exp_path, exist_ok=True)

logger.info("启动联合优化 (EASE + KNN + RP3beta)...")
search_args = SearchInputRecommenderArgs(
    CONSTRUCTOR_POSITIONAL_ARGS=[URM_train], FIT_POSITIONAL_ARGS=[]
)
parameterSearch = SearchBayesianSkopt(
    JointHybridRecommender, evaluator_validation=evaluator_val
)

# space_dict = {
#     "weight_knn": Real(0.1, 2.5), "weight_rp3b": Real(0.1, 2.5),
#     "l2_norm": Real(100, 800), "topK_ease": Integer(500, 4000),
#     "topK_knn": Integer(20, 500), "shrink": Integer(0, 1000),
#     "feature_weighting": Categorical(["none", "BM25", "TF-IDF"]),
#     "alpha": Real(0.5, 1.5), "beta": Real(0.1, 0.8), "topK_rp3b": Integer(10, 300),
# }
# 建议修改后的搜索空间
space_dict = {
    # 融合权重：KNN 调低，RP3b 保持
    "weight_knn": Real(0.01, 0.7),
    "weight_rp3b": Real(0.1, 1.5),
    # EASE：向上试探
    "l2_norm": Real(700, 5000),
    "topK_ease": Integer(1000, 3000),  # 根据 1852 缩窄
    # ItemKNN：向下试探精细度
    "topK_knn": Integer(5, 50),
    "shrink": Integer(50, 200),  # 根据 106 缩窄
    "feature_weighting": Categorical(["TF-IDF"]),  # 锁定表现好的 TF-IDF
    # RP3beta：向上试探 alpha，向下试探 topK
    "alpha": Real(1.0, 2.0),
    "beta": Real(0.2, 0.5),
    "topK_rp3b": Integer(5, 30),
}

parameterSearch.search(
    search_args,
    hyperparameter_search_space=space_dict,
    metric_to_optimize="RECALL",
    cutoff_to_optimize=20,
    n_cases=50,
    n_random_starts=20,
    output_folder_path=exp_path,
    output_file_name_root="Joint_Search_Final",
    save_model="no",
)

# ======================================================
# 4. 验证最优模型并全量生产
# ======================================================
best_params = parameterSearch.metadata_dict["hyperparameters_best"]
best_recall = parameterSearch.metadata_dict["result_on_validation_best"]["RECALL"]

logger.info("--- [Step 4] 验证最优参数性能 ---")

# 【核心修复】：必须先实例化，再 fit，最后评估
best_rec_val = JointHybridRecommender(URM_train)
best_rec_val.fit(**best_params)

# 获取本地验证的全指标（Recall, Precision等）
results_df, _ = evaluator_val.evaluateRecommender(best_rec_val)

logger.info(f"本地验证最佳 Recall@20: {best_recall:.5f}")

# 将最佳参数保存到文本，防止丢失
log_txt_path = os.path.join(exp_path, "Best_Parameters_Summary.txt")
with open(log_txt_path, "w") as f:
    f.write(f"Timestamp: {datetime.datetime.now()}\n")
    f.write(f"Best Local Recall@20: {best_recall}\n")
    f.write(f"Best Parameters: {best_params}\n")

logger.info(f"最优参数已记录至: {log_txt_path}")

# --- 全量生产 ---
logger.info("--- [Step 5] 开始全量数据重训 ---")
final_model = JointHybridRecommender(URM_all, verbose=True)
final_model.fit(**best_params)

# 生成预测
target_users = pd.read_csv(
    os.path.join(project_root, "data/data_target_users_test.csv")
)["user_id"].values
recs = []
for uid in tqdm(target_users, desc="Generating Submission"):
    items = final_model.recommend(uid, cutoff=20)
    recs.append(" ".join(map(str, items)))

# 保存文件
out_dir = os.path.join(project_root, "data/output_data/")
os.makedirs(out_dir, exist_ok=True)
ts = datetime.datetime.now().strftime("%m%d_%H%M")
out_path = os.path.join(out_dir, f"Submission_Joint_KNN_{ts}.csv")
pd.DataFrame({"user_id": target_users, "item_list": recs}).to_csv(out_path, index=False)

logger.info(f"DONE: Submission file saved to: {out_path}")
