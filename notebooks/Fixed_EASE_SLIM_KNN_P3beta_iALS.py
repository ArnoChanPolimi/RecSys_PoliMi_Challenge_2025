# # notebooks\Fixed_EASE_SLIM_KNN_P3beta_iALS.py
# # 5-Model Hybrid: EASE, SLIM, RP3beta, ItemKNN, iALS
# # Weight optimization via Bayesian Search
# # 固定参数，优化权重

# import sys, os, gc, datetime, pickle, logging
# import numpy as np
# import pandas as pd
# from scipy.sparse import csr_matrix
# from tqdm import tqdm

# # 1. Environment Setup
# current_dir = os.path.dirname(os.path.abspath(__file__))
# project_root = os.path.abspath(os.path.join(current_dir, ".."))
# sys.path.append(project_root)

# # Handle NumPy compatibility for the framework
# if not hasattr(np, "in1d"):
#     from numpy.lib.arraysetops import in1d

#     np.in1d = in1d

# os.makedirs(os.path.join(project_root, "result_experiments"), exist_ok=True)
# os.makedirs(os.path.join(project_root, "data/output_data"), exist_ok=True)

# # 强化日志配置
# log_dir = os.path.join(project_root, "log", "Hybrid_5_Model_Search")
# os.makedirs(log_dir, exist_ok=True)
# timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
# log_file = os.path.join(log_dir, f"5_Model_Hybrid_Search_{timestamp}.log")

# logging.basicConfig(
#     level=logging.INFO,
#     format="%(asctime)s [%(levelname)s] %(message)s",
#     handlers=[
#         logging.FileHandler(log_file, encoding="utf-8"),
#         logging.StreamHandler(sys.stdout),
#     ],
# )
# logger = logging.getLogger(__name__)
# logger.info(f"Logging to {log_file}")

# from Recommenders.BaseRecommender import BaseRecommender
# from HyperparameterTuning.SearchBayesianSkopt import SearchBayesianSkopt
# from HyperparameterTuning.SearchAbstractClass import SearchInputRecommenderArgs
# from skopt.space import Real
# from Evaluation.Evaluator import EvaluatorHoldout

# # Algorithm Classes
# from Recommenders.EASE_R.EASE_R_Recommender import EASE_R_Recommender
# from Recommenders.SLIM.SLIMElasticNetRecommender import SLIMElasticNetRecommender
# from Recommenders.GraphBased.RP3betaRecommender import RP3betaRecommender
# from Recommenders.KNN.ItemKNNCFRecommender import ItemKNNCFRecommender
# from Recommenders.MatrixFactorization.IALSRecommender import IALSRecommender


# # ======================================================
# # ScoresHybridRecommender (Enhanced for 5 Models)
# # ======================================================
# class ScoresHybridRecommender(BaseRecommender):
#     RECOMMENDER_NAME = "ScoresHybridRecommender"

#     def __init__(self, URM_train, trained_recommenders, verbose=True):
#         super(ScoresHybridRecommender, self).__init__(URM_train)
#         self.trained_recommenders = trained_recommenders
#         self.verbose = verbose

#     def fit(self, weight_slim=0.6, weight_rp3b=0.3, weight_knn=0.1, weight_ials=0.4):
#         self.w_ease = 1.0  # Anchor weight
#         self.w_slim = weight_slim
#         self.w_rp3b = weight_rp3b
#         self.w_knn = weight_knn
#         self.w_ials = weight_ials

#     def _compute_item_score(self, user_id_array, items_to_compute=None):
#         # 0:EASE, 1:SLIM, 2:RP3b, 3:KNN, 4:iALS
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
#         res_ials = self.trained_recommenders[4]._compute_item_score(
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
#             + (self.w_knn * norm(res_knn))
#             + (self.w_ials * norm(res_ials))
#         )


# # ======================================================
# # Main Pipeline
# # ======================================================

# # Step 1: Data Preparation
# logger.info("Step 1: Preparing Data...")
# df_all = pd.read_csv(os.path.join(project_root, "data/data_train.csv"))
# n_users, n_items = df_all["row"].max() + 1, df_all["col"].max() + 1

# np.random.seed(42)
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

# # Step 2: Pre-train 5 Sub-models
# logger.info("Step 2: Training sub-models (SLIM/EASE/RP3b/KNN/iALS)...")
# save_folder = os.path.join(project_root, "tmp", "Hybrid")
# os.makedirs(save_folder, exist_ok=True)

# # 2.1 SLIM (Cached)
# slim_backup = os.path.join(save_folder, "slim_temp.pkl")
# if os.path.exists(slim_backup):
#     logger.info("Loading SLIM from cache...")
#     with open(slim_backup, "rb") as f:
#         slim = pickle.load(f)
# else:
#     logger.info("Training SLIM...")
#     slim = SLIMElasticNetRecommender(URM_train)
#     slim.fit(topK=1000, l1_ratio=1e-4, alpha=0.01)
#     with open(slim_backup, "wb") as f:
#         pickle.dump(slim, f)

# # 2.2 EASE
# ease = EASE_R_Recommender(URM_train)
# ease.fit(l2_norm=421, topK=2000)

# # 2.3 RP3beta
# rp3b = RP3betaRecommender(URM_train)
# rp3b.fit(topK=200, alpha=1.2, beta=0.36, normalize_similarity=True)

# # 2.4 ItemKNN
# knn = ItemKNNCFRecommender(URM_train)
# knn.fit(topK=100, shrink=100, feature_weighting="TF-IDF")

# # 2.5 iALS (The New Powerhouse)
# ials = IALSRecommender(URM_train)
# ials.fit(num_factors=200, alpha=25.0, reg=0.01, epochs=25, confidence_scaling="log")

# # Step 3: Bayesian Optimization for Weights
# logger.info("Step 3: Bayesian Weight Search...")
# search_args = SearchInputRecommenderArgs(
#     CONSTRUCTOR_POSITIONAL_ARGS=[URM_train, [ease, slim, rp3b, knn, ials]],
#     CONSTRUCTOR_KEYWORD_ARGS={"verbose": False},
#     FIT_POSITIONAL_ARGS=[],
#     FIT_KEYWORD_ARGS={},
# )

# parameterSearch = SearchBayesianSkopt(
#     ScoresHybridRecommender, evaluator_validation=eval_val
# )
# space_dict = {
#     "weight_slim": Real(0.1, 5.0),
#     "weight_rp3b": Real(0.1, 4.0),
#     "weight_knn": Real(0.01, 2.0),
#     "weight_ials": Real(0.1, 4.0),
# }

# parameterSearch.search(
#     search_args,
#     hyperparameter_search_space=space_dict,
#     n_cases=35,
#     n_random_starts=10,
#     output_folder_path="result_experiments/",
#     output_file_name_root="Hybrid_Five_Models",
#     metric_to_optimize="RECALL",
#     cutoff_to_optimize=20,
#     save_model="no",
# )

# # Step 4 & 5: Final Production
# best_params = parameterSearch.metadata_dict["hyperparameters_best"]
# logger.info(f"Optimal Weights: {best_params}")

# logger.info("Step 5: Training Full Data Models...")
# # To save time, reuse logic or re-train all on URM_all
# # (Note: In a real rush, some people use URM_train models for URM_all prediction,
# # but for 0.53, you MUST re-fit on URM_all)

# ease_f = EASE_R_Recommender(URM_all)
# ease_f.fit(l2_norm=421, topK=2000)
# slim_f = SLIMElasticNetRecommender(URM_all)
# slim_f.fit(topK=1113, l1_ratio=1.42e-4, alpha=0.001098)
# rp3b_f = RP3betaRecommender(URM_all)
# rp3b_f.fit(topK=200, alpha=1.2, beta=0.36, normalize_similarity=True)
# knn_f = ItemKNNCFRecommender(URM_all)
# knn_f.fit(topK=100, shrink=100, feature_weighting="TF-IDF")
# ials_f = IALSRecommender(URM_all)
# ials_f.fit(num_factors=200, alpha=25.0, reg=0.01, epochs=25, confidence_scaling="log")

# final_rec = ScoresHybridRecommender(URM_all, [ease_f, slim_f, rp3b_f, knn_f, ials_f])
# final_rec.fit(**best_params)

# # Predict & Export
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
#         f"data/output_data/submission_5model_{datetime.datetime.now().strftime('%m%d_%H%M')}.csv",
#     ),
#     index=False,
# )


# # # ======================================================
# # # 先写个权重和参数都固定的看看
# import sys, os, datetime, logging
# import numpy as np
# import pandas as pd
# from scipy.sparse import csr_matrix
# from tqdm import tqdm

# # ==========================
# # 1. 环境与路径配置
# # ==========================
# current_dir = os.path.dirname(os.path.abspath(__file__))
# project_root = os.path.abspath(os.path.join(current_dir, ".."))
# sys.path.append(project_root)

# # 修复NumPy兼容性
# if not hasattr(np, "in1d"):
#     from numpy.lib.arraysetops import in1d

#     np.in1d = in1d

# output_dir = os.path.join(project_root, "data", "output_data")
# os.makedirs(output_dir, exist_ok=True)

# # 修改脚本中的日志配置部分
# log_dir = os.path.join(project_root, "log", "Hybrid_5_Model_Search")
# os.makedirs(log_dir, exist_ok=True)
# timestamp = datetime.datetime.now().strftime("%m%d_%H%M")
# log_file_path = os.path.join(log_dir, f"Hybrid_Evaluation_{timestamp}.log")

# logging.basicConfig(
#     level=logging.INFO,
#     format="%(asctime)s [%(levelname)s] %(message)s",
#     handlers=[
#         logging.FileHandler(log_file_path, encoding="utf-8"),  # 保存到文件
#         logging.StreamHandler(sys.stdout),  # 输出到窗口
#     ],
# )
# logger = logging.getLogger(__name__)
# logger.info(f"\n Everything is Fixed firstly: Log file created at: {log_file_path}")

# # 导入算法和评估器
# from Recommenders.EASE_R.EASE_R_Recommender import EASE_R_Recommender
# from Recommenders.SLIM.SLIMElasticNetRecommender import SLIMElasticNetRecommender
# from Recommenders.GraphBased.RP3betaRecommender import RP3betaRecommender
# from Recommenders.KNN.ItemKNNCFRecommender import ItemKNNCFRecommender
# from Recommenders.MatrixFactorization.IALSRecommender import IALSRecommender
# from Evaluation.Evaluator import EvaluatorHoldout
# from Recommenders.BaseRecommender import BaseRecommender


# # ==========================
# # 2. 增强型分值融合类
# # ==========================
# class ScoresHybridRecommender(BaseRecommender):
#     RECOMMENDER_NAME = "ScoresHybridRecommender"

#     def __init__(self, URM_train, trained_recommenders):
#         super(ScoresHybridRecommender, self).__init__(URM_train)
#         self.trained_recommenders = trained_recommenders

#     def fit(self, w_ease, w_slim, w_rp3b, w_knn, w_ials):
#         self.weights = [w_ease, w_slim, w_rp3b, w_knn, w_ials]

#     def _compute_item_score(self, user_id_array, items_to_compute=None):
#         def norm(s):
#             s_min = s.min(axis=1, keepdims=True)
#             s_max = s.max(axis=1, keepdims=True)
#             denom = s_max - s_min
#             denom[denom == 0] = 1e-9
#             return (s - s_min) / denom

#         combined_scores = None
#         for i, rec in enumerate(self.trained_recommenders):
#             score = rec._compute_item_score(user_id_array, items_to_compute)
#             normalized_score = norm(score)
#             if combined_scores is None:
#                 combined_scores = self.weights[i] * normalized_score
#             else:
#                 combined_scores += self.weights[i] * normalized_score
#         return combined_scores


# # ==========================
# # 3. 数据加载与本地划分
# # ==========================
# logger.info("Loading data and splitting for local validation...")
# df_all = pd.read_csv(os.path.join(project_root, "data/data_train.csv"))
# n_users, n_items = df_all["row"].max() + 1, df_all["col"].max() + 1

# # 简单的 80/20 划分（按交互划分）
# from sklearn.model_selection import train_test_split

# df_train, df_test = train_test_split(df_all, test_size=0.2, random_state=42)

# URM_train = csr_matrix(
#     (np.ones(len(df_train)), (df_train["row"], df_train["col"])),
#     shape=(n_users, n_items),
# )
# URM_test = csr_matrix(
#     (np.ones(len(df_test)), (df_test["row"], df_test["col"])), shape=(n_users, n_items)
# )
# URM_all = csr_matrix(
#     (np.ones(len(df_all)), (df_all["row"], df_all["col"])), shape=(n_users, n_items)
# )

# # ==========================
# # 4. 固定参数配置
# # ==========================
# # 这些是根据你之前提到的以及Polimi项目常用的强力参数
# params = {
#     "EASE": {"l2_norm": 366.5207555, "topK": 480},
#     "SLIM": {"topK": 1113, "l1_ratio": 1.172e-5, "alpha": 0.00145},
#     "RP3b": {"topK": 31, "alpha": 1.3174, "beta": 0.3845, "normalize_similarity": True},
#     "KNN": {
#         "topK": 1043,
#         "shrink": 1,
#         "similarity": "cosine",
#         "feature_weighting": "TF-IDF",
#     },
#     "iALS": {"num_factors": 100, "alpha": 12, "reg": 0.2, "epochs": 20},  # from colab
# }

# weights = {"w_ease": 1.0, "w_slim": 1.1, "w_rp3b": 0.45, "w_knn": 0.15, "w_ials": 0.55}

# # ==========================
# # 5. 本地验证流程 (Validation)
# # ==========================
# logger.info("--- Starting Local Validation ---")
# sub_models_val = []

# # 训练用于验证的子模型
# logger.info("Training sub-models on URM_train...")
# m1 = EASE_R_Recommender(URM_train)
# m1.fit(**params["EASE"])
# sub_models_val.append(m1)
# m2 = SLIMElasticNetRecommender(URM_train)
# m2.fit(**params["SLIM"])
# sub_models_val.append(m2)
# m3 = RP3betaRecommender(URM_train)
# m3.fit(**params["RP3b"])
# sub_models_val.append(m3)
# m4 = ItemKNNCFRecommender(URM_train)
# m4.fit(**params["KNN"])
# sub_models_val.append(m4)
# m5 = IALSRecommender(URM_train)
# m5.fit(**params["iALS"])
# sub_models_val.append(m5)

# # 融合并评估
# hybrid_val = ScoresHybridRecommender(URM_train, sub_models_val)
# hybrid_val.fit(**weights)

# evaluator = EvaluatorHoldout(URM_test, cutoff_list=[20])
# results, results_str = evaluator.evaluateRecommender(hybrid_val)

# logger.info("LOCAL VALIDATION RESULTS (Recall@20):")
# print(results_str)

# # ==========================
# # 6. 全量训练与生成提交 (Submission)
# # ==========================
# logger.info("--- Starting Full Data Training for Submission ---")
# sub_models_full = []

# # 在URM_all上训练
# m1_f = EASE_R_Recommender(URM_all)
# m1_f.fit(**params["EASE"])
# sub_models_full.append(m1_f)
# m2_f = SLIMElasticNetRecommender(URM_all)
# m2_f.fit(**params["SLIM"])
# sub_models_full.append(m2_f)
# m3_f = RP3betaRecommender(URM_all)
# m3_f.fit(**params["RP3b"])
# sub_models_full.append(m3_f)
# m4_f = ItemKNNCFRecommender(URM_all)
# m4_f.fit(**params["KNN"])
# sub_models_full.append(m4_f)
# m5_f = IALSRecommender(URM_all)
# m5_f.fit(**params["iALS"])
# sub_models_full.append(m5_f)

# final_rec = ScoresHybridRecommender(URM_all, sub_models_full)
# final_rec.fit(**weights)

# # 生成结果
# target_df = pd.read_csv(os.path.join(project_root, "data/data_target_users_test.csv"))
# target_ids = target_df["user_id"].values
# submission = []

# for uid in tqdm(target_ids, desc="Generating submission"):
#     items = final_rec.recommend(uid, cutoff=20)
#     submission.append([uid, " ".join(map(str, items))])

# filename = (
#     f"submission_Hybrid_ValRecall_{datetime.datetime.now().strftime('%m%d_%H%M')}.csv"
# )
# pd.DataFrame(submission, columns=["user_id", "item_list"]).to_csv(
#     os.path.join(output_dir, filename), index=False
# )
# logger.info(f"Process Complete. Submission saved: {filename}")


import sys, os, datetime, logging, gc, pickle
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from tqdm import tqdm
from implicit.als import AlternatingLeastSquares

# ==========================
# 1. 环境与路径配置
# ==========================
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
sys.path.append(project_root)


# ==========================================
# 1. 环境预检 (这一步不通过，后面一秒钟都不会跑)
# ==========================================
def pre_flight_check():
    print("[PRE-CHECK] 正在检测 iALS (implicit) 环境...")
    try:
        import implicit

        # 构造微型测试矩阵
        test_m = csr_matrix(np.random.randint(2, size=(5, 5)).astype(np.float32))
        # 强制使用 native C++ 库进行极速测试
        test_model = AlternatingLeastSquares(
            factors=10, iterations=1, use_native=True, use_cg=True
        )
        test_model.fit(test_m.T, show_progress=False)
        print("[PRE-CHECK] 环境完美！implicit 库可以飞速运行。\n")
    except Exception as e:
        print(f"[PRE-CHECK] 严重错误：你的 implicit 库没装好或者 C++ 编译环境不对！")
        print(f"错误细节: {e}")
        print("请检查执行: pip install implicit")
        sys.exit(1)  # 暴力退出


# 执行预检
pre_flight_check()

# 强制多线程优化
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

# 路径锁定
cache_dir = os.path.join(project_root, "tmp", "Fixed")
output_dir = os.path.join(project_root, "data", "output_data")
os.makedirs(cache_dir, exist_ok=True)
os.makedirs(output_dir, exist_ok=True)

# --- 日志配置：同时输出到控制台和文件 ---
log_filename = f"run_{datetime.datetime.now().strftime('%m%d_%H%M')}.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(os.path.join(output_dir, log_filename)),
    ],
)
logger = logging.getLogger(__name__)

# 导入原生算法 (请确保路径正确)
from Recommenders.EASE_R.EASE_R_Recommender import EASE_R_Recommender
from Recommenders.SLIM.SLIMElasticNetRecommender import SLIMElasticNetRecommender
from Recommenders.GraphBased.RP3betaRecommender import RP3betaRecommender
from Recommenders.KNN.ItemKNNCFRecommender import ItemKNNCFRecommender
from Evaluation.Evaluator import EvaluatorHoldout
from Recommenders.BaseRecommender import BaseRecommender


# ==========================
# 2. 极速 iALS 包装类 (完全修正维度版)
# ==========================
class FastImplicitALSRecommender(BaseRecommender):
    def __init__(self, URM_train):
        super(FastImplicitALSRecommender, self).__init__(URM_train)
        self.model = None

    def fit(self, num_factors=100, alpha=12, reg=0.1, epochs=20):
        # 强制转换为 float32
        URM_conf = (self.URM_train * alpha).astype(np.float32)

        from implicit.als import AlternatingLeastSquares

        self.model = AlternatingLeastSquares(
            factors=num_factors,
            regularization=reg,
            iterations=epochs,
            use_native=True,
            use_cg=True,
            random_state=42,
        )
        # implicit 期待 (Items, Users) 形状
        self.model.fit(URM_conf.T, show_progress=True)

        # 【关键修正】由于我们传入了转置矩阵，implicit 内部的维度是反的：
        # 它以为的 user_factors 其实是 Item 特征
        # 它以为的 item_factors 其实是 User 特征
        self._real_user_factors = self.model.item_factors
        self._real_item_factors = self.model.user_factors

    def _compute_item_score(self, user_id_array, items_to_compute=None):
        # 1. 提取 User 特征 (从 27095 行里取)
        user_factors = self._real_user_factors[user_id_array]

        # 2. 提取 Item 特征 (确保只有 6969 行)
        item_factors = self._real_item_factors[: self.n_items]

        if items_to_compute is not None:
            item_factors = item_factors[items_to_compute]

        # 3. 计算得分 (Batch_Users, Factors) @ (Factors, Items) = (Batch_Users, 6969)
        return np.dot(user_factors, item_factors.T)


# ==========================
# 3. 增强型分值融合类 (带归一化)
# ==========================
class ScoresHybridRecommender(BaseRecommender):
    def __init__(self, URM_train, trained_recommenders):
        super(ScoresHybridRecommender, self).__init__(URM_train)
        self.trained_recommenders = trained_recommenders

    def fit(self, w_ease, w_slim, w_rp3b, w_knn, w_ials):
        self.weights = [w_ease, w_slim, w_rp3b, w_knn, w_ials]

    def _compute_item_score(self, user_id_array, items_to_compute=None):
        def norm(s):
            s_min, s_max = s.min(axis=1, keepdims=True), s.max(axis=1, keepdims=True)
            denom = s_max - s_min
            denom[denom == 0] = 1e-9
            return (s - s_min) / denom

        res = None
        for i, rec in enumerate(self.trained_recommenders):
            score = self.weights[i] * norm(
                rec._compute_item_score(user_id_array, items_to_compute)
            )
            res = score if res is None else res + score
        return res


# ==========================
# 4. 核心训练逻辑 (带存储与日志)
# ==========================
def get_trained_models(URM, mode="val"):
    params = {
        "EASE": {"l2_norm": 366.52},
        "SLIM": {"topK": 1113, "l1_ratio": 1.172e-5, "alpha": 0.00145},  # 01
        # "SLIM": {"topK": 701, "l1_ratio": 0.003115, "alpha": 0.0034822},  # 02
        # "SLIM": {"topK": 150, "l1_ratio": 0.01115, "alpha": 0.0114822},  # 03
        # "SLIM": {"topK": 350, "l1_ratio": 0.01115, "alpha": 0.0114822},  # 04
        # "SLIM": {"topK": 1500, "l1_ratio": 0.01, "alpha": 0.000439},  # 05
        # "SLIM": {"topK": 1500, "l1_ratio": 0.003, "alpha": 0.000439},  # 06
        "RP3b": {
            "topK": 31,
            "alpha": 1.3174,
            "beta": 0.3845,  # 01
            # "beta": 0.8845,  # 03 04
            "normalize_similarity": True,
        },
        "KNN": {
            "topK": 1043,
            "shrink": 1,
            "similarity": "cosine",
            "feature_weighting": "TF-IDF",
        },
        # "iALS": {"num_factors": 100, "alpha": 12, "reg": 0.2, "epochs": 20},
        "iALS": {"num_factors": 200, "alpha": 40, "reg": 0.2, "epochs": 30},
    }

    models = []
    # EASE
    m = EASE_R_Recommender(URM)
    m.fit(**params["EASE"])
    models.append(m)

    # SLIM (强制写盘逻辑)
    cache_name = f"slim_{mode}_fixed.pkl"  # 01
    # cache_name = f"slim_{mode}_fixed02.pkl"  # 02
    # cache_name = f"slim_{mode}_fixed03.pkl"  # 03
    # cache_name = f"slim_{mode}_fixed04.pkl"  # 04
    # cache_name = f"slim_{mode}_fixed05.pkl"  # 05
    # cache_name = f"slim_{mode}_fixed06.pkl"  # 06
    cache_path = os.path.join(cache_dir, cache_name)

    if os.path.exists(cache_path):
        logger.info(f" [LOAD] 发现最佳参数模型: {cache_path}")
        with open(cache_path, "rb") as f:
            m_slim = pickle.load(f)
    else:
        logger.info(f" [TRAIN] 正在全量训练 SLIM ({mode})...")
        m_slim = SLIMElasticNetRecommender(URM)
        m_slim.fit(**params["SLIM"])
        with open(cache_path, "wb") as f:
            pickle.dump(m_slim, f)
        logger.info(f" [SAVE] 模型已持久化到: {cache_path}")
    models.append(m_slim)

    # 其他
    m = RP3betaRecommender(URM)
    m.fit(**params["RP3b"])
    models.append(m)
    m = ItemKNNCFRecommender(URM)
    m.fit(**params["KNN"])
    models.append(m)
    m = FastImplicitALSRecommender(URM)
    m.fit(**params["iALS"])
    models.append(m)
    return models


# ==========================
# 5. 执行流程 (带强制 Recall 打印)
# ==========================
logger.info("Step 1: Loading Data")
df_all = pd.read_csv(os.path.join(project_root, "data/data_train.csv"))
n_users, n_items = df_all["row"].max() + 1, df_all["col"].max() + 1
from sklearn.model_selection import train_test_split

df_train, df_test = train_test_split(df_all, test_size=0.2, random_state=42)
URM_train = csr_matrix(
    (np.ones(len(df_train)), (df_train["row"], df_train["col"])),
    shape=(n_users, n_items),
)
URM_test = csr_matrix(
    (np.ones(len(df_test)), (df_test["row"], df_test["col"])), shape=(n_users, n_items)
)

# 权重
# 01
# w = {
#     "w_ease": 2.5940,
#     "w_slim": 15.8722,
#     "w_rp3b": 2.0037,
#     "w_knn": 1.9065,
#     "w_ials": 4.5769,
# }
w = {
    "w_slim": 16.0,  # 核心：SLIM 01 依然是最准的，给最高权重
    "w_ease": 3.5,  # 辅助：EASE 负责全局覆盖
    "w_ials": 1.5,  # 关键：iALS 权重不要给太高，但要留着它来提供“隐性特征”
    "w_rp3b": 2.2,  # 调节：RP3b 负责对热门进行微调
    "w_knn": 0.5,  # 垫底：KNN 降到最低，只作为极少数长尾情况的补充
}
# 02-1
# w = {
#     "w_ease": 1.2175,
#     "w_slim": 12.169,
#     "w_rp3b": 1.3305,
#     "w_knn": 1.5684,
#     "w_ials": 3.9719225,
# }

# 02-2
# w = {
#     "w_ease": 2.5939,
#     "w_slim": 15.8722,
#     "w_rp3b": 2.0037,
#     "w_knn": 1.9065,
#     "w_ials": 4.5769,
# }

# # 03
# w = {
#     "w_ease": 2.5,  # 稍微调高，用来补齐 SLIM 缩小 topK 后留下的空隙
#     "w_slim": 8.0,  # 降低 SLIM 的统治地位，给其他信号留空间
#     "w_rp3b": 4.0,  # 显著调高，因为 beta 0.88 的信号需要更强的声音才能被听到
#     "w_knn": 0.0,
#     "w_ials": 0.0,
# }

# # 04
# w = {
#     "w_ease": 1.0,  # 稍微调高，用来补齐 SLIM 缩小 topK 后留下的空隙
#     "w_slim": 1.62,  # 降低 SLIM 的统治地位，给其他信号留空间
#     "w_rp3b": 0.0,  # 显著调高，因为 beta 0.88 的信号需要更强的声音才能被听到
#     "w_knn": 0.001,
#     "w_ials": 0.5,
# }

# 验证阶段
logger.info("--- PHASE 1: Validation ---")
val_models = get_trained_models(URM_train, mode="val")
hybrid_val = ScoresHybridRecommender(URM_train, val_models)
hybrid_val.fit(**w)

# 【核心：Recall 打印】
evaluator = EvaluatorHoldout(URM_test, cutoff_list=[20])
results_dict, results_run_string = evaluator.evaluateRecommender(hybrid_val)
logger.info("\n" + "=" * 30 + "\nLOCAL VALIDATION RESULTS\n" + "=" * 30)
logger.info("\n" + results_run_string)  # 强制打印表格到日志和屏幕
print(f"\nCRITICAL METRIC: Recall@20 = {results_dict.loc[20]['RECALL']:.5f}\n")

del val_models
gc.collect()

# 全量阶段
logger.info("--- PHASE 2: Full Training ---")
URM_all = csr_matrix(
    (np.ones(len(df_all)), (df_all["row"], df_all["col"])), shape=(n_users, n_items)
)
full_models = get_trained_models(URM_all, mode="full")
final_rec = ScoresHybridRecommender(URM_all, full_models)
final_rec.fit(**w)

# 生成提交
target_df = pd.read_csv(os.path.join(project_root, "data/data_target_users_test.csv"))
sub = []
for uid in tqdm(target_df["user_id"].values, desc="CSV Exporting"):
    sub.append([uid, " ".join(map(str, final_rec.recommend(uid, cutoff=20)))])

out_name = f"submission_Fixed_{datetime.datetime.now().strftime('%m%d_%H%M')}.csv"
pd.DataFrame(sub, columns=["user_id", "item_list"]).to_csv(
    os.path.join(output_dir, out_name), index=False
)
logger.info(f"Job Finished! Final Submission: {out_name}")
