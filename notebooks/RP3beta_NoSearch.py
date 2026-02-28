# # notebooks\RP3beta_NoSearch.py
# import sys, os, numpy as np, pandas as pd, pickle, datetime, gc
# from scipy.sparse import csr_matrix
# from tqdm import tqdm

# # ==========================
# # 1. 路径与环境配置 (显式命名)
# # ==========================
# FILE_PATH = os.path.abspath(__file__)
# PROJECT_ROOT = os.path.dirname(os.path.dirname(FILE_PATH))
# sys.path.append(PROJECT_ROOT)

# # 输入数据路径
# PATH_DATA_TRAIN = os.path.join(PROJECT_ROOT, "data/data_train.csv")
# PATH_DATA_TARGET = os.path.join(PROJECT_ROOT, "data/data_target_users_test.csv")

# # 物理备份路径 (SLIM 救命文件)
# PATH_CACHE_DIR = os.path.join(PROJECT_ROOT, "tmp/RP3beta_cache_NoSearch")
# os.makedirs(PATH_CACHE_DIR, exist_ok=True)
# PATH_PKL_SLIM_VAL = os.path.join(PATH_CACHE_DIR, "slim_local_val.pkl")
# PATH_PKL_SLIM_ALL = os.path.join(PATH_CACHE_DIR, "slim_full_production.pkl")

# # 输出路径
# PATH_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data/output_data")
# os.makedirs(PATH_OUTPUT_DIR, exist_ok=True)

# from Recommenders.EASE_R.EASE_R_Recommender import EASE_R_Recommender
# from Recommenders.SLIM.SLIMElasticNetRecommender import SLIMElasticNetRecommender
# from Recommenders.GraphBased.RP3betaRecommender import RP3betaRecommender
# from Evaluation.Evaluator import EvaluatorHoldout
# from Recommenders.BaseRecommender import BaseRecommender

# # ==========================
# # 2. 数据处理 (User-based Split)
# # ==========================
# print(f"读取训练数据: {PATH_DATA_TRAIN}")
# df_all = pd.read_csv(PATH_DATA_TRAIN)
# n_u, n_i = df_all["row"].max() + 1, df_all["col"].max() + 1

# np.random.seed(42)
# t_idx, v_idx = [], []
# for _, group in tqdm(df_all.groupby("row"), desc="Splitting"):
#     idx = group.index.values
#     if len(idx) >= 2:
#         np.random.shuffle(idx)
#         split = int(0.8 * len(idx))
#         t_idx.extend(idx[: max(1, split)])
#         v_idx.extend(idx[max(1, split) :])
#     else:
#         t_idx.extend(idx)

# URM_train = csr_matrix(
#     (np.ones(len(t_idx)), (df_all.loc[t_idx, "row"], df_all.loc[t_idx, "col"])),
#     shape=(n_u, n_i),
# )
# URM_val = csr_matrix(
#     (np.ones(len(v_idx)), (df_all.loc[v_idx, "row"], df_all.loc[v_idx, "col"])),
#     shape=(n_u, n_i),
# )
# URM_all = csr_matrix(
#     (np.ones(len(df_all)), (df_all["row"], df_all["col"])), shape=(n_u, n_i)
# )


# def norm(s):
#     return (s - s.min(axis=1, keepdims=True)) / (
#         s.max(axis=1, keepdims=True) - s.min(axis=1, keepdims=True) + 1e-9
#     )


# # ==========================
# # 3. 定义稳健的融合类
# # ==========================
# class ScoresHybridRecommender(BaseRecommender):
#     def __init__(self, URM_train, models, weights):
#         super().__init__(URM_train)
#         self.models = models
#         self.weights = weights

#     def _compute_item_score(self, user_id_array, items_to_compute=None):
#         combined_scores = 0
#         for m, w in zip(self.models, self.weights):
#             combined_scores += w * norm(
#                 m._compute_item_score(user_id_array, items_to_compute)
#             )
#         return combined_scores


# # ==========================
# # 4. Step 0: 本地验证
# # ==========================
# print("\n[Step 0] 启动本地验证...")
# ease_v = EASE_R_Recommender(URM_train)
# # ease_v.fit(l2_norm=1420)
# ease_v.fit(l2_norm=412.66)
# rp3b_v = RP3betaRecommender(URM_train)
# rp3b_v.fit(topK=50, alpha=1.2, beta=0.362458)

# # SLIM 验证集备份逻辑
# if os.path.exists(PATH_PKL_SLIM_VAL):
#     print(f"✅ 加载验证集 SLIM 备份: {PATH_PKL_SLIM_VAL}")
#     with open(PATH_PKL_SLIM_VAL, "rb") as f:
#         slim_v = pickle.load(f)
# else:
#     print("⏳ 训练 SLIM (本地验证用)...")
#     slim_v = SLIMElasticNetRecommender(URM_train)
#     slim_v.fit(topK=1000, l1_ratio=1e-4, alpha=0.01)
#     with open(PATH_PKL_SLIM_VAL, "wb") as f:
#         pickle.dump(slim_v, f)

# local_hybrid = ScoresHybridRecommender(
#     URM_train, [ease_v, slim_v, rp3b_v], [1.0, 0.6, 0.3]
# )
# evaluator = EvaluatorHoldout(URM_val, cutoff_list=[20])
# results, _ = evaluator.evaluateRecommender(local_hybrid)
# # 修复后的写法：先尝试获取 DataFrame 的内容
# if isinstance(results, pd.DataFrame):
#     # 如果 results 是 DataFrame，通常 cutoff 是列名
#     recall_20 = results.loc[20, "RECALL"]
# else:
#     # 如果是嵌套字典
#     recall_20 = results[20]["RECALL"]

# print(f"\n📊 本地验证 Recall@20: {recall_20:.5f}")

# del ease_v, slim_v, rp3b_v, local_hybrid
# gc.collect()

# # ==========================
# # 5. Step 1: 全量重训
# # ==========================
# print("\n[Step 1] 启动全量重训...")
# ease_a = EASE_R_Recommender(URM_all)
# # ease_a.fit(l2_norm=1420)
# ease_a.fit(l2_norm=412.66)
# rp3b_a = RP3betaRecommender(URM_all)
# rp3b_a.fit(topK=50, alpha=1.2, beta=0.362458)

# # SLIM 全量备份逻辑
# if os.path.exists(PATH_PKL_SLIM_ALL):
#     print(f"✅ 加载全量 SLIM 备份: {PATH_PKL_SLIM_ALL}")
#     with open(PATH_PKL_SLIM_ALL, "rb") as f:
#         slim_a = pickle.load(f)
# else:
#     print("⏳ 训练 SLIM (全量生产用)...")
#     slim_a = SLIMElasticNetRecommender(URM_all)
#     slim_a.fit(topK=1000, l1_ratio=1e-4, alpha=0.01)
#     with open(PATH_PKL_SLIM_ALL, "wb") as f:
#         pickle.dump(slim_a, f)

# final_model = ScoresHybridRecommender(
#     URM_all, [ease_a, slim_a, rp3b_a], [1.0, 0.6, 0.3]
# )

# # ==========================
# # 6. 生成预测
# # ==========================
# target_users = pd.read_csv(PATH_DATA_TARGET)["user_id"].values
# recs_list = []
# for uid in tqdm(target_users, desc="Final Predicting"):
#     items = final_model.recommend(uid, cutoff=20, remove_seen_flag=True)
#     recs_list.append(" ".join(map(str, items)))

# ts = datetime.datetime.now().strftime("%m%d_%H%M")
# out_path = os.path.join(PATH_OUTPUT_DIR, f"Submission_RP3beta_Final_{ts}.csv")
# pd.DataFrame({"user_id": target_users, "item_list": recs_list}).to_csv(
#     out_path, index=False
# )
# print(f"\n✅ 全部完成！文件保存在: {out_path}")


# 全部都是固定参数何权重，直接得出结果
import sys, os, numpy as np, pandas as pd, pickle, datetime, gc, logging, time
from scipy.sparse import csr_matrix
from tqdm import tqdm

# ==========================
# 1. 路径与环境配置
# ==========================
FILE_PATH = os.path.abspath(__file__)
PROJECT_ROOT = os.path.dirname(os.path.dirname(FILE_PATH))
sys.path.append(PROJECT_ROOT)

# 创建实验记录文件夹
EXP_LOG_DIR = os.path.join(PROJECT_ROOT, "result_experiments")
os.makedirs(EXP_LOG_DIR, exist_ok=True)

# 配置日志输出到终端和文件
log_filename = os.path.join(EXP_LOG_DIR, "NoSearch_Experiment_Log.txt")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(log_filename, mode="a"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)

# 数据路径
PATH_DATA_TRAIN = os.path.join(PROJECT_ROOT, "data/data_train.csv")
PATH_DATA_TARGET = os.path.join(PROJECT_ROOT, "data/data_target_users_test.csv")
PATH_CACHE_DIR = os.path.join(PROJECT_ROOT, "tmp/RP3beta_cache_NoSearch")
os.makedirs(PATH_CACHE_DIR, exist_ok=True)
PATH_PKL_SLIM_VAL = os.path.join(PATH_CACHE_DIR, "slim_local_val.pkl")
PATH_PKL_SLIM_ALL = os.path.join(PATH_CACHE_DIR, "slim_full_production.pkl")
PATH_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data/output_data")
os.makedirs(PATH_OUTPUT_DIR, exist_ok=True)

from Recommenders.EASE_R.EASE_R_Recommender import EASE_R_Recommender
from Recommenders.SLIM.SLIMElasticNetRecommender import SLIMElasticNetRecommender
from Recommenders.GraphBased.RP3betaRecommender import RP3betaRecommender
from Evaluation.Evaluator import EvaluatorHoldout
from Recommenders.BaseRecommender import BaseRecommender

# ==========================
# 2. 参数设定 (统一管理以便日志记录)
# ==========================
PARAMS = {
    "EASE_l2": 412.66,
    "RP3b_topK": 50,
    "RP3b_alpha": 1.2,
    "RP3b_beta": 0.362458,
    "SLIM_topK": 1000,
    "weights": [1.0, 0.6, 0.3],  # EASE, SLIM, RP3beta
}

# ==========================
# 3. 数据处理 (User-based Split)
# ==========================
logger.info(f"读取训练数据: {PATH_DATA_TRAIN}")
df_all = pd.read_csv(PATH_DATA_TRAIN)
n_u, n_i = df_all["row"].max() + 1, df_all["col"].max() + 1

np.random.seed(42)
t_idx, v_idx = [], []
for _, group in tqdm(df_all.groupby("row"), desc="Splitting"):
    idx = group.index.values
    if len(idx) >= 2:
        np.random.shuffle(idx)
        split = int(0.8 * len(idx))
        t_idx.extend(idx[: max(1, split)])
        v_idx.extend(idx[max(1, split) :])
    else:
        t_idx.extend(idx)

URM_train = csr_matrix(
    (np.ones(len(t_idx)), (df_all.loc[t_idx, "row"], df_all.loc[t_idx, "col"])),
    shape=(n_u, n_i),
)
URM_val = csr_matrix(
    (np.ones(len(v_idx)), (df_all.loc[v_idx, "row"], df_all.loc[v_idx, "col"])),
    shape=(n_u, n_i),
)
URM_all = csr_matrix(
    (np.ones(len(df_all)), (df_all["row"], df_all["col"])), shape=(n_u, n_i)
)


def norm(s):
    return (s - s.min(axis=1, keepdims=True)) / (
        s.max(axis=1, keepdims=True) - s.min(axis=1, keepdims=True) + 1e-9
    )


class ScoresHybridRecommender(BaseRecommender):
    def __init__(self, URM_train, models, weights):
        super().__init__(URM_train)
        self.models = models
        self.weights = weights

    def _compute_item_score(self, user_id_array, items_to_compute=None):
        combined_scores = 0
        for m, w in zip(self.models, self.weights):
            combined_scores += w * norm(
                m._compute_item_score(user_id_array, items_to_compute)
            )
        return combined_scores


# ==========================
# 4. Step 0: 本地验证
# ==========================
logger.info("--- [Step 0] 启动本地验证 ---")
start_time = time.time()

ease_v = EASE_R_Recommender(URM_train)
ease_v.fit(l2_norm=PARAMS["EASE_l2"])

rp3b_v = RP3betaRecommender(URM_train)
rp3b_v.fit(
    topK=PARAMS["RP3b_topK"], alpha=PARAMS["RP3b_alpha"], beta=PARAMS["RP3b_beta"]
)

if os.path.exists(PATH_PKL_SLIM_VAL):
    logger.info(f"加载验证集 SLIM 备份: {PATH_PKL_SLIM_VAL}")
    with open(PATH_PKL_SLIM_VAL, "rb") as f:
        slim_v = pickle.load(f)
else:
    logger.info("训练 SLIM (本地验证用)...")
    slim_v = SLIMElasticNetRecommender(URM_train)
    slim_v.fit(topK=PARAMS["SLIM_topK"], l1_ratio=1e-4, alpha=0.01)
    with open(PATH_PKL_SLIM_VAL, "wb") as f:
        pickle.dump(slim_v, f)

local_hybrid = ScoresHybridRecommender(
    URM_train, [ease_v, slim_v, rp3b_v], PARAMS["weights"]
)
evaluator = EvaluatorHoldout(URM_val, cutoff_list=[20])
results, _ = evaluator.evaluateRecommender(local_hybrid)

# 稳健提取 Recall
if isinstance(results, pd.DataFrame):
    recall_20 = results.loc[20, "RECALL"]
else:
    recall_20 = results[20]["RECALL"]

logger.info(f"本地验证完成! RECALL@20: {recall_20:.5f}")

# 记录详细实验参数到日志文件
with open(log_filename, "a") as f:
    f.write(f"\n[{datetime.datetime.now()}] Experiment Summary:\n")
    f.write(f"RECALL@20: {recall_20:.5f}\n")
    f.write(f"Parameters: {PARAMS}\n")
    f.write("-" * 50 + "\n")

del ease_v, slim_v, rp3b_v, local_hybrid
gc.collect()

# ==========================
# 5. Step 1: 全量重训
# ==========================
logger.info("--- [Step 1] 启动全量重训 ---")
ease_a = EASE_R_Recommender(URM_all)
ease_a.fit(l2_norm=PARAMS["EASE_l2"])

rp3b_a = RP3betaRecommender(URM_all)
rp3b_a.fit(
    topK=PARAMS["RP3b_topK"], alpha=PARAMS["RP3b_alpha"], beta=PARAMS["RP3b_beta"]
)

if os.path.exists(PATH_PKL_SLIM_ALL):
    logger.info(f"加载全量 SLIM 备份: {PATH_PKL_SLIM_ALL}")
    with open(PATH_PKL_SLIM_ALL, "rb") as f:
        slim_a = pickle.load(f)
else:
    logger.info("训练 SLIM (全量生产用)...")
    slim_a = SLIMElasticNetRecommender(URM_all)
    slim_a.fit(topK=PARAMS["SLIM_topK"], l1_ratio=1e-4, alpha=0.01)
    with open(PATH_PKL_SLIM_ALL, "wb") as f:
        pickle.dump(slim_a, f)

final_model = ScoresHybridRecommender(
    URM_all, [ease_a, slim_a, rp3b_a], PARAMS["weights"]
)

# ==========================
# 6. 生成预测
# ==========================
target_users = pd.read_csv(PATH_DATA_TARGET)["user_id"].values
recs_list = []
for uid in tqdm(target_users, desc="Final Predicting"):
    items = final_model.recommend(uid, cutoff=20, remove_seen_flag=True)
    recs_list.append(" ".join(map(str, items)))

ts = datetime.datetime.now().strftime("%m%d_%H%M")
out_path = os.path.join(PATH_OUTPUT_DIR, f"Submission_RP3beta_Final_{ts}.csv")
pd.DataFrame({"user_id": target_users, "item_list": recs_list}).to_csv(
    out_path, index=False
)

duration = (time.time() - start_time) / 60
logger.info(f"✅ 全部完成! 耗时: {duration:.2f} min")
logger.info(f"文件保存在: {out_path}")
logger.info("实验日志已记录至: " + log_filename)
