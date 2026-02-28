# # notebooks\run_SLIMElasticNet.py
# import os
# import sys
# import time
# import logging
# import numpy as np
# import pandas as pd
# import scipy.sparse as sps

# # ==================== Project root ====================
# current_dir = os.path.dirname(os.path.abspath(__file__))
# project_root = os.path.dirname(current_dir)
# sys.path.insert(0, project_root)

# # ==================== Log & temp paths ====================
# log_dir = os.path.join(project_root, "log")
# tmp_dir = os.path.join(project_root, "tmp", "log")
# os.makedirs(log_dir, exist_ok=True)
# os.makedirs(tmp_dir, exist_ok=True)
# log_file_path = os.path.join(log_dir, "run_SLIMElasticNet.log")

# # ==================== Logging config ====================
# logging.basicConfig(
#     level=logging.INFO,
#     format="%(asctime)s [%(levelname)s] %(message)s",
#     handlers=[
#         logging.FileHandler(log_file_path, mode="w"),
#         logging.StreamHandler(sys.stdout),
#     ],
# )

# logging.info("=" * 70)
# logging.info("SLIM ElasticNet pipeline started (Optimized with Sampling)")
# logging.info(f"Project root: {project_root}")
# logging.info("=" * 70)


# # ==================== Data loading ====================
# def load_data():
#     logging.info("Loading data")

#     train_df = pd.read_csv(os.path.join(project_root, "data", "data_train.csv"))
#     logging.info(f"Train interactions: {train_df.shape[0]}")

#     test_df = pd.read_csv(
#         os.path.join(project_root, "data", "data_target_users_test.csv")
#     )
#     test_users = test_df.iloc[:, 0].values.astype(np.int32)
#     logging.info(f"Target users: {len(test_users)}")

#     n_users = train_df["row"].max() + 1
#     n_items = train_df["col"].max() + 1

#     URM_all = sps.csr_matrix(
#         (np.ones(len(train_df)), (train_df["row"], train_df["col"])),
#         shape=(n_users, n_items),
#         dtype=np.float32,
#     )

#     logging.info(f"URM shape: {n_users} users x {n_items} items")
#     logging.info(f"URM nnz: {URM_all.nnz}")

#     return URM_all, test_users


# # ==================== Main ====================
# def main():
#     start_total = time.time()

#     try:
#         # 1. Load data
#         URM_all, test_users = load_data()

#         # 2. Train / validation split
#         logging.info("Splitting train/validation")
#         from Data_manager.split_functions.split_train_validation_random_holdout import (
#             split_train_in_two_percentage_user_wise,
#         )

#         np.random.seed(42)
#         URM_train, URM_validation = split_train_in_two_percentage_user_wise(
#             URM_all, train_percentage=0.8, verbose=False
#         )

#         logging.info(f"Train nnz: {URM_train.nnz}")
#         logging.info(f"Validation nnz: {URM_validation.nnz}")

#         # 3. Bayesian Hyperparameter Search
#         logging.info("Starting Bayesian hyperparameter search...")
#         from Recommenders.SLIM.SLIMElasticNetRecommender import (
#             SLIMElasticNetRecommender,
#         )
#         from HyperparameterTuning.SearchBayesianSkopt import SearchBayesianSkopt
#         from HyperparameterTuning.SearchAbstractClass import SearchInputRecommenderArgs
#         from Evaluation.Evaluator import EvaluatorHoldout
#         from skopt.space import Integer, Real, Categorical

#         # ==========================================
#         # NEW: Evaluator Sampling (5000 users)
#         # ==========================================
#         val_users_with_interactions = np.where(URM_validation.sum(axis=1).A1 > 0)[0]
#         SAMPLE_SIZE = 5000

#         if len(val_users_with_interactions) > SAMPLE_SIZE:
#             np.random.seed(42)
#             sampled_users = np.random.choice(
#                 val_users_with_interactions, size=SAMPLE_SIZE, replace=False
#             )
#             all_users = np.arange(URM_validation.shape[0])
#             ignore_users = np.setdiff1d(all_users, sampled_users)

#             logging.info(f"Sampling {SAMPLE_SIZE} users for faster evaluation")
#             evaluator_validation = EvaluatorHoldout(
#                 URM_validation,
#                 cutoff_list=[20],
#                 exclude_seen=True,
#                 ignore_users=ignore_users.tolist(),
#             )
#         else:
#             evaluator_validation = EvaluatorHoldout(
#                 URM_validation, cutoff_list=[20], exclude_seen=True
#             )

#         recommender_class = SLIMElasticNetRecommender
#         search = SearchBayesianSkopt(
#             recommender_class=recommender_class,
#             evaluator_validation=evaluator_validation,
#             verbose=True,
#         )

#         # --------------------------
#         # Optimized Search Space for 0.53
#         # --------------------------
#         search_space = {
#             "topK": Integer(200, 1900),
#             "l1_ratio": Real(
#                 1e-6, 0.08, prior="log-uniform"
#             ),  # Max 0.01 to keep it dense/expressive
#             "alpha": Real(1e-5, 0.3, prior="log-uniform"),
#             "positive_only": Categorical([True]),
#         }

#         recommender_input_args = SearchInputRecommenderArgs(
#             CONSTRUCTOR_POSITIONAL_ARGS=[URM_train],
#             FIT_KEYWORD_ARGS={},
#         )

#         start_train = time.time()
#         search.search(
#             recommender_input_args=recommender_input_args,
#             hyperparameter_search_space=search_space,
#             metric_to_optimize="RECALL",
#             cutoff_to_optimize=20,
#             n_cases=30,
#             n_random_starts=10,
#             output_folder_path=tmp_dir,
#             output_file_name_root="SLIMElasticNet_Bayesian",
#         )

#         best_params = search.get_best_parameters()
#         logging.info(f"Best hyperparameters found: {best_params}")
#         # --- 插入在 search.search(...) 之后 ---
#         logging.info("=" * 30 + " Search Trajectory Review " + "=" * 30)
#         metadata = search.metadata_dict
#         for i, res in enumerate(metadata.get("result_on_validation_list", [])):
#             # 这里的 20 是 cutoff，RECALL 必须大写
#             val = res.get(20, {}).get("RECALL", 0.0)
#             logging.info(f"No.{i+1:2d} times | Recall@20: {val:.6f}")
#         logging.info("=" * 70)

#         # 4. Final Full Evaluation (Optional check)
#         logging.info("Validating best model on ALL validation users...")
#         best_model = SLIMElasticNetRecommender(URM_train)
#         best_model.fit(**best_params)

#         # Use a fresh evaluator without ignore_users for a true score
#         evaluator_full = EvaluatorHoldout(
#             URM_validation, cutoff_list=[20], exclude_seen=True
#         )
#         _, results_str = evaluator_full.evaluateRecommender(best_model)
#         logging.info(f"Full Validation Results: {results_str}")

#         # 5. Retrain on full data
#         logging.info("Step 5: Training final model on Full URM (Train+Val)...")
#         final_model = SLIMElasticNetRecommender(URM_all)
#         final_model.fit(**best_params)

#         # 6. Generate submission
#         logging.info("Step 6: Generating submission file")
#         timestamp = time.strftime("%Y%m%d_%H%M%S")
#         submission_name = f"submission_SLIM_ElasticNet_{timestamp}.csv"
#         submission_path = os.path.join(project_root, "data", submission_name)

#         target_ids = test_users
#         recs = []
#         # Using batching logic from your previous script but optimized for speed
#         for user_id in tqdm(target_ids, desc="Predicting"):
#             recommended_items = final_model.recommend(user_id, cutoff=20)
#             recs.append(" ".join(map(str, recommended_items)))

#         pd.DataFrame({"user_id": target_ids, "item_list": recs}).to_csv(
#             submission_path, index=False
#         )
#         logging.info(f"Submission saved to: {submission_path}")
#         logging.info(f"Total pipeline runtime: {time.time() - start_total:.1f} seconds")

#     except Exception:
#         logging.exception("Pipeline execution failed")


# if __name__ == "__main__":
#     from tqdm import tqdm

#     main()


# notebooks/run_SLIM_Optimized.py
import os, sys, time, logging, datetime, pickle
import numpy as np
import pandas as pd
import scipy.sparse as sps
from tqdm import tqdm

# ==================== 项目路径配置 ====================
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.insert(0, project_root)

# 创建必要目录
os.makedirs(os.path.join(project_root, "tmp/Fixed"), exist_ok=True)
log_dir = os.path.join(project_root, "log/4_Model")
os.makedirs(log_dir, exist_ok=True)

# ==================== 日志增强配置 ====================
timestamp = datetime.datetime.now().strftime("%m%d_%H%M")
log_file = os.path.join(log_dir, f"SLIM_Search_{timestamp}.log")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(log_file, encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)

# ==================== 核心逻辑 ====================


def main():
    start_total = time.time()
    try:
        # 1. 加载数据
        train_df = pd.read_csv(os.path.join(project_root, "data", "data_train.csv"))
        n_users = train_df["row"].max() + 1
        n_items = train_df["col"].max() + 1
        URM_all = sps.csr_matrix(
            (np.ones(len(train_df)), (train_df["row"], train_df["col"])),
            shape=(n_users, n_items),
            dtype=np.float32,
        )

        # 2. 划分验证集 (80/20)
        from Data_manager.split_functions.split_train_validation_random_holdout import (
            split_train_in_two_percentage_user_wise,
        )

        np.random.seed(42)
        URM_train, URM_validation = split_train_in_two_percentage_user_wise(
            URM_all, train_percentage=0.8, verbose=False
        )

        # 3. 配置抽样验证器 (加速搜索的关键：只测 5000 人)
        from Evaluation.Evaluator import EvaluatorHoldout

        val_users_with_interactions = np.where(URM_validation.sum(axis=1).A1 > 0)[0]
        SAMPLE_SIZE = 5000
        np.random.seed(42)
        sampled_users = np.random.choice(
            val_users_with_interactions,
            size=min(len(val_users_with_interactions), SAMPLE_SIZE),
            replace=False,
        )
        ignore_users = np.setdiff1d(np.arange(n_users), sampled_users)

        evaluator_validation = EvaluatorHoldout(
            URM_validation, cutoff_list=[20], ignore_users=ignore_users.tolist()
        )
        logger.info(
            f"使用抽样验证: {len(sampled_users)} 用户 (总有效验证用户: {len(val_users_with_interactions)})"
        )

        # 4. 贝叶斯搜索
        from Recommenders.SLIM.SLIMElasticNetRecommender import (
            SLIMElasticNetRecommender,
        )
        from HyperparameterTuning.SearchBayesianSkopt import SearchBayesianSkopt
        from HyperparameterTuning.SearchAbstractClass import SearchInputRecommenderArgs
        from skopt.space import Integer, Real, Categorical

        search = SearchBayesianSkopt(
            SLIMElasticNetRecommender, evaluator_validation=evaluator_validation
        )

        # 搜索空间微调（参考 0.53 经验）
        search_space = {
            "topK": Integer(500, 1500),
            "l1_ratio": Real(1e-5, 0.01, prior="log-uniform"),
            "alpha": Real(1e-4, 0.1, prior="log-uniform"),
            "positive_only": Categorical([True]),
        }

        recommender_input_args = SearchInputRecommenderArgs(
            CONSTRUCTOR_POSITIONAL_ARGS=[URM_train]
        )

        logger.info("开始贝叶斯搜索...")
        search.search(
            recommender_input_args=recommender_input_args,
            hyperparameter_search_space=search_space,
            n_cases=30,
            n_random_starts=10,
            output_folder_path=os.path.join(project_root, "result_experiments/"),
            output_file_name_root=f"SLIM_Tuning_{timestamp}",
            metric_to_optimize="RECALL",
            cutoff_to_optimize=20,
        )

        # 5. 保存并导出最佳全量模型 (核心优化点)
        best_params = search.get_best_parameters()
        logger.info(f"搜索完成。最佳参数: {best_params}")

        # 训练全量模型
        logger.info("正在使用全量数据训练最终模型并保存 PKL...")
        final_model = SLIMElasticNetRecommender(URM_all)
        final_model.fit(**best_params)

        # 存盘，供其他混合脚本使用
        save_path = os.path.join(project_root, "tmp/Fixed", "slim_full_fixed.pkl")
        with open(save_path, "wb") as f:
            pickle.dump(final_model, f)
        logger.info(f"全量模型已保存至: {save_path}")

        # 6. 生成提交文件
        test_df = pd.read_csv(
            os.path.join(project_root, "data", "data_target_users_test.csv")
        )
        target_ids = test_df.iloc[:, 0].values

        recs = []
        for user_id in tqdm(target_ids, desc="Generating Submission"):
            recommended_items = final_model.recommend(user_id, cutoff=20)
            recs.append(" ".join(map(str, recommended_items)))

        sub_path = os.path.join(
            project_root, "data/output_data", f"submission_SLIM_Only_{timestamp}.csv"
        )
        pd.DataFrame({"user_id": target_ids, "item_list": recs}).to_csv(
            sub_path, index=False
        )
        logger.info(f"提交文件已生成: {sub_path}")

    except Exception as e:
        logger.exception("程序运行出错")


if __name__ == "__main__":
    main()
