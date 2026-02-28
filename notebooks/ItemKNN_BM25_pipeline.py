# notebooks\ItemKNN_BM25_pipeline.py
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ItemKNN_BM25_pipeline.py - 简化版
只保留关键步骤，直接输出Recall@20
"""

import sys
import os
import logging
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import datetime

# ==========================
# 设置路径
# ==========================
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
sys.path.append(project_root)

# ==========================
# 导入必要的模块
# ==========================
from Recommenders.KNN.ItemKNNCFRecommender import ItemKNNCFRecommender
from HyperparameterTuning.SearchBayesianSkopt import SearchBayesianSkopt
from Evaluation.Evaluator import EvaluatorHoldout
from HyperparameterTuning.SearchAbstractClass import SearchInputRecommenderArgs
from skopt.space import Integer, Real, Categorical

# ==========================
# 1. 加载数据
# ==========================
print("===== 1. Loading data =====")
train_csv = "data/data_train.csv"
target_users_csv = "data/data_target_users_test.csv"

df_train = pd.read_csv(train_csv)
df_target_users = pd.read_csv(target_users_csv)

n_users = df_train["row"].max() + 1
n_items = df_train["col"].max() + 1
print(f"Users: {n_users}, Items: {n_items}")

# ==========================
# 2. 构建URM矩阵
# ==========================
print("===== 2. Building URM matrix =====")
URM_all = csr_matrix(
    (np.ones(len(df_train)), (df_train["row"], df_train["col"])),
    shape=(n_users, n_items),
)
print(f"URM non-zero elements: {URM_all.nnz}")

# ==========================
# 3. 划分训练/验证集
# ==========================
print("===== 3. Splitting train/validation sets =====")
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
print(f"Train: {URM_train.nnz}, Validation: {URM_val.nnz}")

# ==========================
# 4. 设置评估器
# ==========================
print("===== 4. Setting up evaluator =====")

cutoff_list = [20]
SAMPLE_SIZE = 5000

val_users_with_interactions = np.where(URM_val.sum(axis=1).A1 > 0)[0]
total_users_with_interactions = len(val_users_with_interactions)

if total_users_with_interactions > SAMPLE_SIZE:
    np.random.seed(42)
    sampled_users = np.random.choice(
        val_users_with_interactions, size=SAMPLE_SIZE, replace=False
    )
    all_users = np.arange(URM_val.shape[0])
    ignore_users = np.setdiff1d(all_users, sampled_users)
    evaluator_validation = EvaluatorHoldout(
        URM_val,
        cutoff_list=cutoff_list,
        exclude_seen=True,
        ignore_users=ignore_users.tolist(),
        verbose=False,
    )
else:
    evaluator_validation = EvaluatorHoldout(
        URM_val, cutoff_list=cutoff_list, exclude_seen=True, verbose=False
    )

# ==========================
# 5. 贝叶斯搜索调优
# ==========================
print("===== 5. Bayesian search for ItemKNN-BM25 =====")

# 定义参数搜索空间
hyperparameter_search_space = {
    "topK": Integer(20, 2000, prior="log-uniform"),
    "shrink": Real(1, 400, prior="uniform"),
    "similarity": Categorical(["cosine", "jaccard", "dice", "euclidean"]),
    "normalize": Categorical([True, False]),
}

# 创建贝叶斯搜索对象
bayes_search = SearchBayesianSkopt(
    ItemKNNCFRecommender,
    evaluator_validation=evaluator_validation,
    verbose=True,
)

# 定义推荐器输入参数
recommender_input_args = SearchInputRecommenderArgs(
    CONSTRUCTOR_POSITIONAL_ARGS=[URM_train],
    CONSTRUCTOR_KEYWORD_ARGS={"verbose": False},
    FIT_POSITIONAL_ARGS=[],
    FIT_KEYWORD_ARGS={
        "feature_weighting": "BM25",
        "URM_bias": False,
    },
)

# 创建临时输出目录
tmp_output_dir = "tmp/log"
os.makedirs(tmp_output_dir, exist_ok=True)

# 运行贝叶斯搜索
print("Starting Bayesian search...")
bayes_search.search(
    recommender_input_args=recommender_input_args,
    hyperparameter_search_space=hyperparameter_search_space,
    metric_to_optimize="RECALL",
    cutoff_to_optimize=20,
    n_cases=35,
    n_random_starts=10,
    output_folder_path=tmp_output_dir + os.sep,
    output_file_name_root="ItemKNN_BM25_BayesSearch",
    save_model="last",
    save_metadata=True,
)

# ==========================
# 6. 获取最佳结果
# ==========================
print("=" * 60)
print("BAYESIAN SEARCH RESULTS")
print("=" * 60)

# 提取最佳参数和Recall@20
best_params = {}
best_recall = 0

if hasattr(bayes_search, "metadata_dict") and bayes_search.metadata_dict:
    metadata = bayes_search.metadata_dict
    best_params = metadata.get("hyperparameters_best", {})
    best_result = metadata.get("result_on_validation_best", {})

    if best_params:
        print(f"✅ Best parameters found")

        # 提取Recall@20 - 处理不同格式
        if isinstance(best_result, dict):
            # 尝试键20（整数）
            if 20 in best_result and isinstance(best_result[20], dict):
                best_recall = best_result[20].get("RECALL", 0)
            # 尝试键"20"（字符串）
            elif "20" in best_result and isinstance(best_result["20"], dict):
                best_recall = best_result["20"].get("RECALL", 0)
            # 直接包含RECALL
            elif "RECALL" in best_result:
                best_recall = best_result.get("RECALL", 0)

        print(f"Recall@20: {best_recall:.6f}")
        print(f"Best parameters: {best_params}")
    else:
        print("No best parameters found")
        best_params = {
            "topK": 100,
            "shrink": 100,
            "similarity": "cosine",
            "normalize": True,
        }
else:
    print("Bayesian search failed")
    best_params = {
        "topK": 100,
        "shrink": 100,
        "similarity": "cosine",
        "normalize": True,
    }

print("=" * 60)

# ==========================
# 7. 全量训练
# ==========================
print("\n===== 6. Full training with best parameters =====")
URM_full = URM_train + URM_val

try:
    final_model = ItemKNNCFRecommender(URM_full, verbose=True)

    fit_kwargs = {
        "topK": best_params.get("topK", 100),
        "shrink": best_params.get("shrink", 100),
        "similarity": best_params.get("similarity", "cosine"),
        "normalize": best_params.get("normalize", True),
        "feature_weighting": "BM25",
        "URM_bias": False,
    }

    print(f"Training with: {fit_kwargs}")
    final_model.fit(**fit_kwargs)
    print("Training completed")

except Exception as e:
    print(f"Training error: {e}")
    raise

# ==========================
# 8. 生成提交文件
# ==========================
print("\n===== 7. Generating submission CSV =====")

output_dir = os.path.join(project_root, "data", "output_data")
os.makedirs(output_dir, exist_ok=True)

timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
submission_filename = f"ItemKNN_BM25_{timestamp}.csv"
submission_path = os.path.join(output_dir, submission_filename)

submission = []
target_users = df_target_users["user_id"].values

for user_id in tqdm(target_users, desc="Generating recommendations"):
    try:
        recommended_items = final_model.recommend(user_id, cutoff=20)
        item_list_str = " ".join(map(str, recommended_items))
        submission.append([user_id, item_list_str])
    except Exception as e:
        submission.append([user_id, ""])

submission_df = pd.DataFrame(submission, columns=["user_id", "item_list"])
submission_df.to_csv(submission_path, index=False)
print(f"Submission saved: {submission_filename}")

# ==========================
# 9. 最终结果汇总
# ==========================
print("\n" + "=" * 60)
print("FINAL RESULTS")
print("=" * 60)
print(f"ItemKNN-BM25 Recall@20: {best_recall:.6f}")
print(f"Parameters: {best_params}")
print(f"Submission file: {submission_filename}")
print("=" * 60)
