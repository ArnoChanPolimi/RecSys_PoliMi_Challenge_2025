# notebooks\Search_wight_EASE_SLIM_KNN_iALS_P3beta.py
import sys, os, datetime, logging, gc, pickle
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from tqdm import tqdm
import optuna

# ==========================
# 1. 环境与路径配置
# ==========================
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
sys.path.append(project_root)

# 【根据要求修改输出路径】
output_base_dir = os.path.join(project_root, "log", "Search_5_fixedPara")
os.makedirs(output_base_dir, exist_ok=True)

# 缓存路径保持不变（读取 SLIM 缓存）
cache_dir = os.path.join(project_root, "tmp", "Fixed")
os.makedirs(cache_dir, exist_ok=True)

# 强制多线程优化
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

# 日志配置
log_filename = f"Weight_Opt_{datetime.datetime.now().strftime('%m%d_%H%M')}.log"
log_path = os.path.join(output_base_dir, log_filename)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(log_path, encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)

# 算法导入
from Recommenders.EASE_R.EASE_R_Recommender import EASE_R_Recommender
from Recommenders.SLIM.SLIMElasticNetRecommender import SLIMElasticNetRecommender
from Recommenders.GraphBased.RP3betaRecommender import RP3betaRecommender
from Recommenders.KNN.ItemKNNCFRecommender import ItemKNNCFRecommender
from Evaluation.Evaluator import EvaluatorHoldout
from Recommenders.BaseRecommender import BaseRecommender


# ==========================
# 2. 核心算法类
# ==========================
class FastImplicitALSRecommender(BaseRecommender):
    def __init__(self, URM_train):
        super(FastImplicitALSRecommender, self).__init__(URM_train)
        self.model = None

    def fit(self, num_factors=100, alpha=12, reg=0.2, epochs=20):
        from implicit.als import AlternatingLeastSquares

        URM_conf = (self.URM_train * alpha).astype(np.float32)
        self.model = AlternatingLeastSquares(
            factors=num_factors,
            regularization=reg,
            iterations=epochs,
            use_native=True,
            use_cg=True,
            random_state=42,
        )
        self.model.fit(URM_conf.T, show_progress=False)
        self._real_user_factors = self.model.item_factors
        self._real_item_factors = self.model.user_factors

    def _compute_item_score(self, user_id_array, items_to_compute=None):
        user_factors = self._real_user_factors[user_id_array]
        item_factors = self._real_item_factors[: self.n_items]
        if items_to_compute is not None:
            item_factors = item_factors[items_to_compute]
        return np.dot(user_factors, item_factors.T)


class ScoresHybridRecommender(BaseRecommender):
    def __init__(self, URM_train, trained_recommenders):
        super(ScoresHybridRecommender, self).__init__(URM_train)
        self.trained_recommenders = trained_recommenders

    def fit(self, w_ease, w_slim, w_rp3b, w_knn, w_ials):
        self.weights = [w_ease, w_slim, w_rp3b, w_knn, w_ials]

    def _compute_item_score(self, user_id_array, items_to_compute=None):
        def norm(s):
            s_min = s.min(axis=1, keepdims=True)
            s_max = s.max(axis=1, keepdims=True)
            denom = np.maximum((s_max - s_min), 1e-9)
            return (s - s_min) / denom

        res = None
        for i, rec in enumerate(self.trained_recommenders):
            if self.weights[i] <= 1e-4:
                continue  # 权重过小跳过计算
            score = self.weights[i] * norm(
                rec._compute_item_score(user_id_array, items_to_compute)
            )
            res = score if res is None else res + score
        return res


# ==========================
# 3. 模型加载逻辑 (使用缓存)
# ==========================
def load_trained_models(URM, mode="val"):
    params = {
        "EASE": {"l2_norm": 366.52},
        # "SLIM": {"topK": 1113, "l1_ratio": 1.172e-5, "alpha": 0.00145}, # 01
        "SLIM": {"topK": 701, "l1_ratio": 0.003115, "alpha": 0.0034822},  # 02
        "RP3b": {
            "topK": 31,
            "alpha": 1.3174,
            "beta": 0.3845,
            "normalize_similarity": True,
        },
        "KNN": {
            "topK": 1043,
            "shrink": 1,
            "similarity": "cosine",
            "feature_weighting": "TF-IDF",
        },
        "iALS": {"num_factors": 100, "alpha": 12, "reg": 0.2, "epochs": 20},
    }
    models = []
    # 1. EASE
    logger.info("Fitting EASE...")
    m = EASE_R_Recommender(URM)
    m.fit(**params["EASE"])
    models.append(m)

    # 2. SLIM (严格读取缓存，不存在则停止)
    # cache_path = os.path.join(cache_dir, f"slim_{mode}_fixed.pkl")
    cache_path = os.path.join(cache_dir, f"slim_{mode}_fixed02.pkl")
    if os.path.exists(cache_path):
        logger.info(f"Loading SLIM cache: {cache_path}")
        with open(cache_path, "rb") as f:
            models.append(pickle.load(f))
    else:
        # 如果缓存不存在，直接打印错误并退出，防止误触发长时间训练
        logger.error(f"CRITICAL ERROR: SLIM cache NOT found at {cache_path}!")
        logger.error("Please run the SLIM training script first. Terminating...")
        sys.exit(1)

    # 3. Others
    logger.info("Fitting RP3beta, KNN, iALS...")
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
# 4. 主流程
# ==========================
def main():
    logger.info(f"Starting experiment. All outputs will be in: {output_base_dir}")
    df_all = pd.read_csv(os.path.join(project_root, "data/data_train.csv"))
    n_users, n_items = df_all["row"].max() + 1, df_all["col"].max() + 1

    from sklearn.model_selection import train_test_split

    df_train, df_test = train_test_split(df_all, test_size=0.2, random_state=42)
    URM_train = csr_matrix(
        (np.ones(len(df_train)), (df_train["row"], df_train["col"])),
        shape=(n_users, n_items),
    )
    URM_test = csr_matrix(
        (np.ones(len(df_test)), (df_test["row"], df_test["col"])),
        shape=(n_users, n_items),
    )

    # --- 验证阶段 ---
    val_models = load_trained_models(URM_train, mode="val")
    evaluator = EvaluatorHoldout(URM_test, cutoff_list=[20])

    def objective(trial):
        # 搜索范围从 0 开始以支持模型自动剔除
        w_ease = trial.suggest_float("w_ease", 0.0, 10.0)
        w_slim = trial.suggest_float("w_slim", 0.0, 16.0)
        w_rp3b = trial.suggest_float("w_rp3b", 0.0, 4.0)
        w_knn = trial.suggest_float("w_knn", 0.0, 3.0)
        w_ials = trial.suggest_float("w_ials", 0.0, 5.5)

        hybrid = ScoresHybridRecommender(URM_train, val_models)
        hybrid.fit(w_ease, w_slim, w_rp3b, w_knn, w_ials)
        results_dict, _ = evaluator.evaluateRecommender(hybrid)
        return results_dict.loc[20]["RECALL"]

    logger.info("Starting Optuna Weight Search...")
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=50)

    best_w = study.best_params
    logger.info(f"Best Weights Found: {best_w}")
    logger.info(f"Best Recall@20: {study.best_value:.6f}")

    # --- 全量生成结果 ---
    logger.info("Finalizing: Full Training...")
    URM_all = csr_matrix(
        (np.ones(len(df_all)), (df_all["row"], df_all["col"])), shape=(n_users, n_items)
    )
    full_models = load_trained_models(URM_all, mode="full")
    final_rec = ScoresHybridRecommender(URM_all, full_models)
    final_rec.fit(**best_w)

    target_df = pd.read_csv(
        os.path.join(project_root, "data/data_target_users_test.csv")
    )
    sub = []
    for uid in tqdm(target_df["user_id"].values, desc="CSV Exporting"):
        sub.append([uid, " ".join(map(str, final_rec.recommend(uid, cutoff=20)))])

    out_name = (
        f"submission_Search_5_{datetime.datetime.now().strftime('%m%d_%H%M')}.csv"
    )
    pd.DataFrame(sub, columns=["user_id", "item_list"]).to_csv(
        os.path.join(output_base_dir, out_name), index=False
    )
    logger.info(f"Process Finished! Submission saved in {output_base_dir}")


if __name__ == "__main__":
    main()
