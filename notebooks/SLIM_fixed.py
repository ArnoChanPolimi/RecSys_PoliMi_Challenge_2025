# notebooks\SLIM_fixed.py
import os
import sys
import time
import logging
import numpy as np
import pandas as pd
import scipy.sparse as sps
from tqdm import tqdm

# ==================== Project root ====================
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.insert(0, project_root)

# ==================== Log paths ====================
# 修改日志路径为 log/SLIM
log_dir = os.path.join(project_root, "log", "SLIM")
os.makedirs(log_dir, exist_ok=True)
log_file_path = os.path.join(log_dir, "SLIM_fixed.log")

# ==================== Logging config ====================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(log_file_path, mode="w"),
        logging.StreamHandler(sys.stdout),  # 确保打印到终端
    ],
)

# ==================== Best Parameters ====================
# 请在此处填入你已经知道的最佳参数
BEST_PARAMS = {
    "topK": 1113,
    "l1_ratio": 0.00001172,
    "alpha": 0.00145,
    "positive_only": True,
}


# ==================== Data loading ====================
def load_data():
    logging.info("Loading data...")
    train_df = pd.read_csv(os.path.join(project_root, "data", "data_train.csv"))
    test_df = pd.read_csv(
        os.path.join(project_root, "data", "data_target_users_test.csv")
    )

    test_users = test_df.iloc[:, 0].values.astype(np.int32)

    n_users = train_df["row"].max() + 1
    n_items = train_df["col"].max() + 1

    URM_all = sps.csr_matrix(
        (np.ones(len(train_df)), (train_df["row"], train_df["col"])),
        shape=(n_users, n_items),
        dtype=np.float32,
    )

    logging.info(f"URM All: {n_users} users x {n_items} items, nnz={URM_all.nnz}")
    return URM_all, test_users


def main():
    start_total = time.time()
    logging.info("=" * 70)
    logging.info("SLIM ElasticNet: Local Validation & Full Retrain")
    logging.info(f"Fixed Parameters: {BEST_PARAMS}")
    logging.info("=" * 70)

    try:
        # 1. Load data
        URM_all, test_users = load_data()

        # 2. Train / validation split
        from Data_manager.split_functions.split_train_validation_random_holdout import (
            split_train_in_two_percentage_user_wise,
        )

        logging.info("Step 2: Splitting data for local validation (80/20)...")
        URM_train, URM_validation = split_train_in_two_percentage_user_wise(
            URM_all, train_percentage=0.8, verbose=False
        )

        # 3. Local Validation
        from Recommenders.SLIM.SLIMElasticNetRecommender import (
            SLIMElasticNetRecommender,
        )
        from Evaluation.Evaluator import EvaluatorHoldout

        logging.info("Step 3: Training on URM_train for validation...")
        val_recommender = SLIMElasticNetRecommender(URM_train)
        val_recommender.fit(**BEST_PARAMS)

        evaluator_validation = EvaluatorHoldout(
            URM_validation, cutoff_list=[20], exclude_seen=True
        )
        results_df, results_str = evaluator_validation.evaluateRecommender(
            val_recommender
        )

        # 显式输出参数和对应的 Recall 分数
        recall_20 = results_df.loc[20]["RECALL"]
        logging.info("+" * 40)
        logging.info(f"LOCAL VALIDATION COMPLETE")
        logging.info(f"Parameters: {BEST_PARAMS}")
        logging.info(f"RECALL@20: {recall_20:.6f}")
        logging.info("+" * 40)
        logging.info(f"Full metrics:\n{results_str}")

        # 4. Full Retrain
        logging.info("Step 4: Retraining on Full URM (Train + Val)...")
        final_recommender = SLIMElasticNetRecommender(URM_all)
        final_recommender.fit(**BEST_PARAMS)

        # 5. Generate submission
        logging.info("Step 5: Generating submission file...")
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        submission_path = os.path.join(
            project_root, "log", "SLIM", f"fixed_submission_SLIM_{timestamp}.csv"
        )

        recs = []
        for user_id in tqdm(test_users, desc="Predicting"):
            recommended_items = final_recommender.recommend(
                user_id, cutoff=20
            )  # 比赛通常要求10
            recs.append(" ".join(map(str, recommended_items)))

        pd.DataFrame({"user_id": test_users, "item_list": recs}).to_csv(
            submission_path, index=False
        )

        logging.info(f"Submission saved to: {submission_path}")
        logging.info(f"Total runtime: {time.time() - start_total:.1f} seconds")

    except Exception:
        logging.exception("Pipeline failed")


if __name__ == "__main__":
    main()
