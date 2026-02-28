# notebooks\Hybrid_Turbo_Search.py
import sys, os, gc, datetime, pickle, logging
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from tqdm import tqdm

# 1. 环境配置与目录创建
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
sys.path.append(project_root)

os.makedirs(os.path.join(project_root, "result_experiments"), exist_ok=True)
save_folder = os.path.join(project_root, "tmp", "Hybrid")
os.makedirs(save_folder, exist_ok=True)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

from Recommenders.BaseRecommender import BaseRecommender
from HyperparameterTuning.SearchBayesianSkopt import SearchBayesianSkopt
from HyperparameterTuning.SearchAbstractClass import SearchInputRecommenderArgs
from skopt.space import Real, Integer
from Evaluation.Evaluator import EvaluatorHoldout

# 算法类导入
from Recommenders.EASE_R.EASE_R_Recommender import EASE_R_Recommender
from Recommenders.SLIM.SLIMElasticNetRecommender import SLIMElasticNetRecommender
from Recommenders.GraphBased.RP3betaRecommender import RP3betaRecommender
from Recommenders.KNN.ItemKNNCFRecommender import ItemKNNCFRecommender


# ======================================================
# 融合容器类：Turbo 版 (支持轻模型动态参数)
# ======================================================
class TurboHybridRecommender(BaseRecommender):
    RECOMMENDER_NAME = "TurboHybridRecommender"

    def __init__(self, URM_train, slim_model, ease_model):
        super(TurboHybridRecommender, self).__init__(URM_train)
        self.slim = slim_model
        self.ease = ease_model
        self.rp3b = RP3betaRecommender(URM_train)
        self.knn = ItemKNNCFRecommender(URM_train)

    def fit(
        self,
        weight_slim,
        weight_rp3b,
        weight_knn,
        alpha_rp3,
        beta_rp3,
        topK_rp3,
        shrink_knn,
        topK_knn,
    ):

        self.w_ease = 1.0
        self.w_slim = weight_slim
        self.w_rp3b = weight_rp3b
        self.w_knn = weight_knn

        # --- 修复位置：删除了 verbose=False ---
        self.rp3b.fit(alpha=alpha_rp3, beta=beta_rp3, topK=int(topK_rp3))
        self.knn.fit(
            shrink=int(shrink_knn), topK=int(topK_knn), feature_weighting="TF-IDF"
        )

    def _compute_item_score(self, user_id_array, items_to_compute=None):
        def norm(s):
            s_min = s.min(axis=1, keepdims=True)
            s_max = s.max(axis=1, keepdims=True)
            return (s - s_min) / (s_max - s_min + 1e-9)

        res_ease = self.ease._compute_item_score(user_id_array, items_to_compute)
        res_slim = self.slim._compute_item_score(user_id_array, items_to_compute)
        res_rp3b = self.rp3b._compute_item_score(user_id_array, items_to_compute)
        res_knn = self.knn._compute_item_score(user_id_array, items_to_compute)

        return (
            (self.w_ease * norm(res_ease))
            + (self.w_slim * norm(res_slim))
            + (self.w_rp3b * norm(res_rp3b))
            + (self.w_knn * norm(res_knn))
        )


# ======================================================
# 主流程
# ======================================================

# --- Step 1: 数据准备 ---
logger.info("正在加载并划分数据...")
df_all = pd.read_csv(os.path.join(project_root, "data/data_train.csv"))
n_users, n_items = df_all["row"].max() + 1, df_all["col"].max() + 1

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

# --- Step 2: 预训练重模型 (利用备份避开 SLIM 耗时) ---
backup_file = os.path.join(save_folder, "slim_temp.pkl")
if os.path.exists(backup_file):
    logger.info("发现 SLIM 备份，正在加载...")
    with open(backup_file, "rb") as f:
        slim = pickle.load(f)
else:
    logger.info("训练 SLIM (首次运行约 50min)...")
    slim = SLIMElasticNetRecommender(URM_train)
    slim.fit(topK=1000, l1_ratio=1e-4, alpha=0.01)
    with open(backup_file, "wb") as f:
        pickle.dump(slim, f)

logger.info("训练 EASE...")
ease = EASE_R_Recommender(URM_train)
ease.fit(l2_norm=221, topK=2734)

# --- Step 3: 联合搜索 (权重 + 轻模型参数) ---
logger.info("🚀 启动 Turbo 贝叶斯搜索 (约 30-40min)...")
search_args = SearchInputRecommenderArgs(
    CONSTRUCTOR_POSITIONAL_ARGS=[URM_train, slim, ease],
    FIT_POSITIONAL_ARGS=[],
)

parameterSearch = SearchBayesianSkopt(
    TurboHybridRecommender, evaluator_validation=eval_val
)

# 定义搜索空间：包含 3 个权重和 4 个算法内部参数
space_dict = {
    "weight_slim": Real(0.1, 8.0),
    "weight_rp3b": Real(0.1, 5.0),
    "weight_knn": Real(0.01, 3.0),
    "alpha_rp3": Real(0.6, 1.5),
    "beta_rp3": Real(0.1, 0.9),
    "topK_rp3": Integer(50, 1000),
    "shrink_knn": Integer(1, 1000),
    "topK_knn": Integer(50, 1000),  # 放开 KNN 的 topK 搜索
}

parameterSearch.search(
    search_args,
    hyperparameter_search_space=space_dict,
    n_cases=40,
    n_random_starts=15,
    output_folder_path="result_experiments/",
    output_file_name_root="Turbo_Hybrid_Final",
    metric_to_optimize="RECALL",
    cutoff_to_optimize=20,
    save_model="no",
)

# --- Step 4: 全量生产预测 ---
best_params = parameterSearch.metadata_dict["hyperparameters_best"]
logger.info(f"搜索完成！最佳组合: {best_params}")

logger.info("全量数据重训 (Using URM_all)...")
ease_f = EASE_R_Recommender(URM_all)
ease_f.fit(l2_norm=221, topK=2734)
slim_f = SLIMElasticNetRecommender(URM_all)
slim_f.fit(topK=1000, l1_ratio=1e-4, alpha=0.01)

# 使用最佳参数初始化最终推荐器
final_rec = TurboHybridRecommender(URM_all, slim_f, ease_f)
final_rec.fit(**best_params)

# 生成提交
target_ids = pd.read_csv(os.path.join(project_root, "data/data_target_users_test.csv"))[
    "user_id"
].values
recs = []
for uid in tqdm(target_ids, desc="Final Predicting"):
    items = final_rec.recommend(uid, cutoff=20)
    recs.append(" ".join(map(str, items)))

out_name = f"submission_turbo_{datetime.datetime.now().strftime('%m%d_%H%M')}.csv"
pd.DataFrame({"user_id": target_ids, "item_list": recs}).to_csv(
    os.path.join(project_root, f"data/output_data/{out_name}"), index=False
)
logger.info(f"完成！预测已保存至: data/output_data/{out_name}")
