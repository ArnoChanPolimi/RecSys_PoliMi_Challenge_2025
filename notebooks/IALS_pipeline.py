# notebooks/IALS_pipeline.py
import sys
import os
import logging
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import datetime

# 限制线程数，防止隐式库过载
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

# ==========================
# 修复NumPy版本兼容性问题
# ==========================
# 检查并修复np.in1d问题
if not hasattr(np, "in1d"):
    # 在新版NumPy中，in1d被移动到了np.lib.arraysetops
    try:
        from numpy.lib.arraysetops import in1d

        np.in1d = in1d
        print(f"Imported in1d from numpy.lib.arraysetops")
    except ImportError:
        # 如果找不到，使用np.isin作为替代
        np.in1d = np.isin
        print(f"Using np.isin as alternative for np.in1d")

# 检查并修复np.asscalar问题（如果也存在）
if not hasattr(np, "asscalar"):
    np.asscalar = lambda x: x.item()


# ==========================
# 设置项目根目录到 Python 搜索路径
# ==========================
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
sys.path.append(project_root)

from Recommenders.MatrixFactorization.IALSRecommender import IALSRecommender
from HyperparameterTuning.SearchBayesianSkopt import SearchBayesianSkopt
from Evaluation.Evaluator import EvaluatorHoldout
from HyperparameterTuning.SearchAbstractClass import SearchInputRecommenderArgs

# ==========================
# 极速 iALS 优化版 Recommender
# ==========================
from Recommenders.BaseRecommender import BaseRecommender


class FastImplicitALSRecommender(BaseRecommender):
    def __init__(self, URM_train):
        super(FastImplicitALSRecommender, self).__init__(URM_train)
        self.model = None

    def fit(
        self,
        num_factors=100,
        alpha=15,
        reg=0.01,
        epochs=15,
        use_native=True,
        use_cg=True,
    ):
        import implicit

        # 工业级库 implicit 训练时输入是 Item-User (I x U)
        URM_conf = (self.URM_train * alpha).astype(np.float32)

        self.model = implicit.als.AlternatingLeastSquares(
            factors=num_factors,
            regularization=reg,
            iterations=epochs,
            use_native=use_native,
            use_cg=use_cg,
            calculate_training_loss=False,
            random_state=42,
        )

        # 训练输入：(Items, Users)
        self.model.fit(URM_conf.T, show_progress=False)

        # 【核心修正】逻辑对齐：
        # implicit 的 user_factors 实际上对应我们原始 URM 的 items
        # implicit 的 item_factors 实际上对应我们原始 URM 的 users
        # 我们在这里把它们换回来，让外部 recommend 调用时 ID 不越界
        self._real_user_factors = self.model.item_factors
        self._real_item_factors = self.model.user_factors

    def _compute_item_score(self, user_id_array, items_to_compute=None):
        # 使用修正后的特征向量
        user_factors = self._real_user_factors[
            user_id_array
        ]  # 此时行数是 27095，不会越界
        item_factors = self._real_item_factors  # 此时行数是 6969

        if items_to_compute is not None:
            item_factors = item_factors[items_to_compute]

        # 计算得分: (Batch_Users, Factors) * (Items, Factors).T -> (Batch_Users, Items)
        scores = np.dot(user_factors, item_factors.T)
        return scores


# ==========================
# 日志配置
# ==========================
# ==========================
# 1. 路径与日志配置 (修复路径兼容性)
# ==========================
log_dir = os.path.join(project_root, "log", "iALS")
if not os.path.exists(log_dir):
    os.makedirs(log_dir, exist_ok=True)

log_file_path = os.path.join(log_dir, "IALS_pipeline.log")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        # 使用 utf-8 编码防止 Windows 环境下写入中文报错
        logging.FileHandler(log_file_path, mode="w", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)

logger.info(f"Logging directed to: {log_file_path}")

# ==========================
# 1. 加载数据
# ==========================
logger.info("===== 1. Data Loading =====")
train_csv = "data/data_train.csv"
target_users_csv = "data/data_target_users_test.csv"

try:
    df_train = pd.read_csv(train_csv)
    logger.info(f"Train data loaded successfully, shape={df_train.shape}")
except Exception as e:
    logger.exception(f"Failed to load train data: {e}")
    raise

try:
    df_target_users = pd.read_csv(target_users_csv)
    logger.info(f"Target users data loaded successfully, shape={df_target_users.shape}")
except Exception as e:
    logger.exception(f"Failed to load target users: {e}")
    raise

n_users = df_train["row"].max() + 1
n_items = df_train["col"].max() + 1
logger.info(f"Number of Users: {n_users}, Number of Items: {n_items}")

# ==========================
# 2. 构建稀疏矩阵
# ==========================
logger.info("===== 2. Building Sparse Matrix URM_all =====")
URM_all = csr_matrix(
    (np.ones(len(df_train)), (df_train["row"], df_train["col"])),
    shape=(n_users, n_items),
)
logger.info(f"URM_all constructed, nnz={URM_all.nnz}")

# ==========================
# 3. 划分训练集/验证集（按用户）
# ==========================
logger.info("===== 3. Splitting Train/Validation Sets =====")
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
logger.info(f"Split complete: URM_train nnz={URM_train.nnz}, URM_val nnz={URM_val.nnz}")

# ==========================
# 4. 设置评估器 - 优化版（只评估部分随机用户）
# ==========================
logger.info("===== 4. Setting Up Evaluator =====")

cutoff_list = [20]
SAMPLE_SIZE = 5000

val_users_with_interactions = np.where(URM_val.sum(axis=1).A1 > 0)[0]
total_users_with_interactions = len(val_users_with_interactions)
logger.info(
    f"Total users with interactions in validation set: {total_users_with_interactions}"
)

if total_users_with_interactions > SAMPLE_SIZE:
    # 随机抽样
    np.random.seed(42)  # 固定随机种子
    sampled_users = np.random.choice(
        val_users_with_interactions, size=SAMPLE_SIZE, replace=False
    )

    # 创建ignore_users列表（除了抽样用户外，其他用户都忽略）
    all_users = np.arange(URM_val.shape[0])
    ignore_users = np.setdiff1d(all_users, sampled_users)

    logger.info(f"Randomly sampling {SAMPLE_SIZE} users for evaluation")

    evaluator_validation = EvaluatorHoldout(
        URM_val,
        cutoff_list=cutoff_list,
        exclude_seen=True,
        ignore_users=ignore_users.tolist(),  # 只评估sampled_users
        verbose=False,
    )
else:
    # 如果验证集用户太少，就评估所有有交互的用户
    logger.info(
        f"Evaluating all {total_users_with_interactions} users with interactions"
    )
    evaluator_validation = EvaluatorHoldout(
        URM_val, cutoff_list=cutoff_list, exclude_seen=True, verbose=False
    )

logger.info("Using EvaluatorHoldout for validation")

# ==========================
# 5. 使用贝叶斯搜索选择最佳参数
# ==========================
logger.info("===== 5. Bayesian Hyperparameter Search =====")
from skopt.space import Integer, Real

# 缩小搜索范围以加速
hyperparameter_search_space = {
    "num_factors": Integer(50, 230),
    "alpha": Real(1, 45),
    "reg": Real(0.0005, 0.03, prior="log-uniform"),
    "epochs": Integer(1, 2),
}

# 使用贝叶斯搜索，传入老师的评估器
# bayes_search = SearchBayesianSkopt(
#     IALSRecommender,
#     evaluator_validation=evaluator_validation,
#     verbose=True,
# )

# ✅ 正确写法：
# 1. 告诉教练，我们要训练哪个算法：FastImplicitALSRecommender
# 2. 告诉教练，用哪个评估器：evaluator_validation
bayes_search = SearchBayesianSkopt(
    FastImplicitALSRecommender,  # 使用我们刚才定义的极速类
    evaluator_validation=evaluator_validation,
    verbose=True,
)

logger.info("Starting Bayesian Search...")

# 修改这里：移除FIT_KEYWORD_ARGS中的固定epochs
recommender_input_args = SearchInputRecommenderArgs(
    CONSTRUCTOR_POSITIONAL_ARGS=[URM_train],
    CONSTRUCTOR_KEYWORD_ARGS={},
    FIT_POSITIONAL_ARGS=[],
    FIT_KEYWORD_ARGS={},
)

timestamp_suffix = datetime.datetime.now().strftime("%H%M%S")
# 调用贝叶斯搜索
bayes_search.search(
    recommender_input_args=recommender_input_args,
    hyperparameter_search_space=hyperparameter_search_space,
    metric_to_optimize="RECALL",
    cutoff_to_optimize=20,
    n_cases=25,
    n_random_starts=7,
    output_folder_path="data/data_output",
    # output_file_name_root="IALS_BayesSearch",
    output_file_name_root=f"IALS_Search_{timestamp_suffix}",  # 使用动态名称避开 PermissionError
    save_model="no",
    save_metadata=True,
)

# 安全地获取最佳参数
try:
    if (
        hasattr(bayes_search, "metadata_dict")
        and bayes_search.metadata_dict
        and "hyperparameters_best" in bayes_search.metadata_dict
    ):
        best_params = bayes_search.metadata_dict["hyperparameters_best"]
        logger.info(f"Bayesian Search Complete. Best Params: {best_params}")

        best_epochs = best_params.get("epochs", 10)

        # 打印 best_params 对应的 Recall@20
        best_result = bayes_search.metadata_dict.get("result_on_validation_best", {})
        if isinstance(best_result, dict) and 20 in best_result:
            best_recall_20 = best_result[20].get("RECALL", 0)
        elif isinstance(best_result, dict) and "RECALL" in best_result:
            best_recall_20 = best_result["RECALL"]
        else:
            best_recall_20 = 0

        logger.info(
            f"[BAYES BEST] num_factors={best_params.get('num_factors', 50)}, "
            f"alpha={best_params.get('alpha', 15.0)}, reg={best_params.get('reg', 0.01)}, "
            f"epochs={best_epochs} | "
            f"Recall@20 = {best_recall_20:.6f}"
        )

    else:
        logger.warning("Bayesian Search found no valid parameters, using defaults")
        best_params = {"num_factors": 50, "alpha": 15.0, "reg": 0.01, "epochs": 10}
except Exception as e:
    logger.warning(f"Error retrieving best parameters: {e}, using defaults")
    best_params = {"num_factors": 50, "alpha": 15.0, "reg": 0.01, "epochs": 10}

# ==========================
# 6. 全量训练
# ==========================
logger.info("===== 6. Full Training on All Data =====")
URM_full = URM_train + URM_val
try:
    # final_model = IALSRecommender(URM_full)
    final_model = FastImplicitALSRecommender(URM_full)

    # 修改这里：使用贝叶斯搜索找到的最佳epochs
    best_epochs = best_params.get("epochs", 20)

    final_model.fit(
        epochs=20,
        num_factors=best_params.get("num_factors", 100),
        alpha=best_params.get("alpha", 25.0),
        reg=best_params.get("reg", 0.01),
        confidence_scaling="log",
        # num_threads=0,  # 必须加，否则这里会卡很久
    )
    logger.info(f"Full training complete using epochs={best_epochs}")
except Exception as e:
    logger.exception(f"Error during full training: {e}")
    raise

# ==========================
# 7. 生成提交 CSV
# ==========================
output_dir = os.path.join(project_root, "data", "output_data")
os.makedirs(output_dir, exist_ok=True)

timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
submission_filename = (
    f"IALS_numf{best_params['num_factors']}_"
    f"alpha{best_params['alpha']}_reg{best_params['reg']}_{timestamp}.csv"
)
submission_path = os.path.join(output_dir, submission_filename)

logger.info(f"===== 7. Generating Submission CSV at: {submission_path} =====")
submission_list = []

for user_id in tqdm(df_target_users["user_id"].values):
    try:
        recommended_items = final_model.recommend(user_id, cutoff=20)
        item_list_str = " ".join(map(str, recommended_items))
        submission_list.append([user_id, item_list_str])
    except Exception as e:
        logger.warning(f"Error generating recommendation for user {user_id}: {e}")
        submission_list.append([user_id, ""])

submission_df = pd.DataFrame(submission_list, columns=["user_id", "item_list"])
submission_df.to_csv(submission_path, index=False)
logger.info(f"{submission_filename} generated successfully!")
