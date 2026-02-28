# notebooks\Joint_Search_SLIM_Master.py
import sys, os, gc, datetime, pickle, logging
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from tqdm import tqdm

# 1. 环境配置
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
sys.path.append(project_root)

# 目录准备
EXP_LOG_DIR = os.path.join(project_root, "result_experiments")
OUTPUT_DIR = os.path.join(project_root, "data/output_data")
os.makedirs(EXP_LOG_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 日志配置 - 强制 UTF-8 编码，防止 Windows GBK 报错
log_file = os.path.join(EXP_LOG_DIR, "Joint_Search_SLIM_Master.log")
file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
stream_handler = logging.StreamHandler(sys.stdout)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[file_handler, stream_handler],
)
logger = logging.getLogger(__name__)

# 导入算法
from Recommenders.BaseRecommender import BaseRecommender
from Recommenders.EASE_R.EASE_R_Recommender import EASE_R_Recommender
from Recommenders.SLIM.SLIMElasticNetRecommender import SLIMElasticNetRecommender
from Recommenders.GraphBased.RP3betaRecommender import RP3betaRecommender
from Recommenders.KNN.ItemKNNCFRecommender import ItemKNNCFRecommender
from HyperparameterTuning.SearchBayesianSkopt import SearchBayesianSkopt
from HyperparameterTuning.SearchAbstractClass import SearchInputRecommenderArgs
from skopt.space import Real, Integer, Categorical
from Evaluation.Evaluator import EvaluatorHoldout


# ======================================================
# 2. 核心融合容器：支持 SLIM 缓存
# ======================================================
class MasterHybridRecommender(BaseRecommender):
    RECOMMENDER_NAME = "MasterHybridRecommender"

    def __init__(self, URM_train, verbose=False):
        super(MasterHybridRecommender, self).__init__(URM_train)
        self.URM_train = URM_train
        self.verbose = verbose
        # SLIM 缓存属性
        self.slim_instance = None

    def fit(
        self,
        l2_norm=336.5,
        topK_ease=480,  # EASE
        alpha_rp3=1.317,
        beta_rp3=0.3846,
        topK_rp3=31,  # RP3b
        topK_knn=1043,
        shrink=1,  # KNN
        weight_ease=1.0,
        weight_slim=0.9,
        weight_rp3b=0.4,
        weight_knn=0.2,
    ):  # 权重

        # A. SLIM 逻辑：固定参数训练一次，之后永不重练 (除非手动重置)
        if self.slim_instance is None:
            if self.verbose:
                logger.info("Training SLIM base (once)...")
            self.slim_instance = SLIMElasticNetRecommender(self.URM_train)
            # 这里使用 SLIM 的经典优质参数
            self.slim_instance.fit(topK=1000, l1_ratio=1e-4, alpha=0.01)

        # B. EASE
        self.ease = EASE_R_Recommender(self.URM_train)
        self.ease.fit(l2_norm=l2_norm, topK=int(topK_ease))

        # C. RP3beta
        self.rp3b = RP3betaRecommender(self.URM_train)
        self.rp3b.fit(
            topK=int(topK_rp3),
            alpha=alpha_rp3,
            beta=beta_rp3,
            normalize_similarity=True,
        )

        # D. ItemKNN
        self.knn = ItemKNNCFRecommender(self.URM_train)
        self.knn.fit(topK=int(topK_knn), shrink=shrink, feature_weighting="TF-IDF")

        # 权重赋值
        self.w_ease = weight_ease
        self.w_slim = weight_slim
        self.w_rp3b = weight_rp3b
        self.w_knn = weight_knn

    def _compute_item_score(self, user_id_array, items_to_compute=None):
        def norm(s):
            s_min = s.min(axis=1, keepdims=True)
            s_max = s.max(axis=1, keepdims=True)
            return (s - s_min) / (s_max - s_min + 1e-9)

        s_ease = self.ease._compute_item_score(user_id_array, items_to_compute)
        s_slim = self.slim_instance._compute_item_score(user_id_array, items_to_compute)
        s_rp3b = self.rp3b._compute_item_score(user_id_array, items_to_compute)
        s_knn = self.knn._compute_item_score(user_id_array, items_to_compute)

        return (
            (self.w_ease * norm(s_ease))
            + (self.w_slim * norm(s_slim))
            + (self.w_rp3b * norm(s_rp3b))
            + (self.w_knn * norm(s_knn))
        )


# ======================================================
# 3. 数据准备 (User-based Split)
# ======================================================
logger.info("Step 1: 划分数据...")
df_all = pd.read_csv(os.path.join(project_root, "data/data_train.csv"))
n_u, n_i = df_all["row"].max() + 1, df_all["col"].max() + 1

np.random.seed(42)
train_idx, val_idx = [], []
for _, group in df_all.groupby("row"):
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
# 4. 贝叶斯联合优化
# ======================================================
logger.info("Step 2: 启动联合搜索 (SLIM 已缓存模式)...")
logger.info("Step 2: 启动联合搜索 (SLIM 已缓存模式)...")

# 修复逻辑：
# 1. verbose 是传给 __init__ 的，所以放进 CONSTRUCTOR_KEYWORD_ARGS
# 2. fit 不需要 verbose，所以 FIT_KEYWORD_ARGS 保持为空字典 {}
search_args = SearchInputRecommenderArgs(
    CONSTRUCTOR_POSITIONAL_ARGS=[URM_train],
    CONSTRUCTOR_KEYWORD_ARGS={"verbose": True},  # 这里才是 verbose 该待的地方
    FIT_POSITIONAL_ARGS=[],
    FIT_KEYWORD_ARGS={},  # 必须为空，因为 MasterHybridRecommender.fit 不接收 verbose
)
parameterSearch = SearchBayesianSkopt(
    MasterHybridRecommender, evaluator_validation=evaluator_val
)

space_dict = {
    # 权重优化
    "weight_ease": Real(0.5, 4.0),
    "weight_slim": Real(0.5, 8.0),
    "weight_rp3b": Real(0.1, 2.0),
    "weight_knn": Real(0.01, 1.0),
    # EASE 参数
    "l2_norm": Real(100, 4000),
    "topK_ease": Integer(500, 3000),
    # RP3beta 参数
    "alpha_rp3": Real(0.5, 1.8),
    "beta_rp3": Real(0.1, 0.6),
    "topK_rp3": Integer(20, 200),
    # ItemKNN 参数
    "topK_knn": Integer(20, 300),
    "shrink": Integer(0, 500),
}

parameterSearch.search(
    search_args,
    hyperparameter_search_space=space_dict,
    metric_to_optimize="RECALL",
    cutoff_to_optimize=20,
    n_cases=40,
    n_random_starts=15,
    output_folder_path=EXP_LOG_DIR,
    output_file_name_root="Master_Joint_Search",
    save_model="no",
)

# ======================================================
# 5. 最优参数全量生产 (核心修复：实例化 -> fit -> evaluate)
# ======================================================
best_params = parameterSearch.metadata_dict["hyperparameters_best"]
best_recall = parameterSearch.metadata_dict["result_on_validation_best"]["RECALL"]

logger.info(f"DONE: 搜索完成。最佳 Recall@20: {best_recall:.5f}")
print(f"最佳配置: {best_params}")
print(f"最佳 Recall@20: {best_recall:.5f}")

# 记录最佳参数报告
report_file = os.path.join(EXP_LOG_DIR, "Joint_Search_SLIM_Master_Best_Params.txt")
with open(report_file, "w", encoding="utf-8") as f:
    f.write(f"Best Recall@20: {best_recall}\n")
    f.write(f"Best Configuration: {best_params}\n")

# --- 全量重训流程 ---
logger.info("Step 3: 启动全量重训 (URM_all)...")
# 1. 实例化新模型（针对全量数据）
final_model = MasterHybridRecommender(URM_all, verbose=True)
# 2. 调用 FIT。注意：由于是新实例，SLIM 会在 URM_all 上重新训练一次，这是正确的。
final_model.fit(**best_params)

# 生成预测
target_ids = pd.read_csv(os.path.join(project_root, "data/data_target_users_test.csv"))[
    "user_id"
].values
recs = []
for uid in tqdm(target_ids, desc="Final Predicting"):
    items = final_model.recommend(uid, cutoff=20)
    recs.append(" ".join(map(str, items)))

# 保存 CSV
ts = datetime.datetime.now().strftime("%m%d_%H%M")
out_path = os.path.join(OUTPUT_DIR, f"Submission_Master_Joint_{ts}.csv")
pd.DataFrame({"user_id": target_ids, "item_list": recs}).to_csv(out_path, index=False)

logger.info(f"COMPLETE: 结果已保存至 {out_path}")
