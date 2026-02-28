# high_user_pipeline_bayes_final_dynamic_fusion.py

import sys
import logging
import numpy as np
import pandas as pd
import os
from collections import defaultdict
from scipy.sparse import csr_matrix
from sklearn.model_selection import train_test_split
import json
import datetime

# ==========================
# Project root & path setup
# ==========================
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
sys.path.append(project_root)

# 导入推荐算法
from Evaluation.Evaluator import EvaluatorHoldout
from Recommenders.EASE_R.EASE_R_Recommender import EASE_R_Recommender
from Recommenders.SLIM.SLIMElasticNetRecommender import SLIMElasticNetRecommender
from Recommenders.KNN.ItemKNNCFRecommender import ItemKNNCFRecommender
from Recommenders.GraphBased.P3alphaRecommender import P3alphaRecommender
from HyperparameterTuning.SearchBayesianSkopt import SearchBayesianSkopt
from HyperparameterTuning.SearchAbstractClass import SearchInputRecommenderArgs
from skopt.space import Real, Integer

# ==========================
# Logging configuration
# ==========================
log_dir = "./log/Hybird"
os.makedirs(log_dir, exist_ok=True)
logging.basicConfig(
    filename=os.path.join(log_dir, "bayesian_optimization_final.log"),
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

print("\n" + "=" * 80)
print("HIGH USER BAYESIAN OPTIMIZATION (80%训练 + 20%测试)")
print("=" * 80)

# ==========================
# 1️⃣ 加载 High 用户原始数据
# ==========================
high_csv = "data/grouped/group_high.csv"
df_high = pd.read_csv(high_csv)
print(f"✓ High user data loaded, shape={df_high.shape}")

# ==========================
# 2️⃣ 用户列表和统计
# ==========================
high_users = df_high["row"].unique()
n_high_users = len(high_users)
n_items = df_high["col"].max() + 1
print(f"✓ Number of High users: {n_high_users}, Number of items: {n_items}")

# ==========================
# 3️⃣ 拆分训练/测试集 (80% / 20%)
# ==========================
train_idx, test_idx = [], []

for uid, user_data in df_high.groupby("row"):
    if len(user_data) < 2:
        train_idx.extend(user_data.index)
    else:
        train_rows, test_rows = train_test_split(
            user_data.index, test_size=0.2, random_state=42
        )
        train_idx.extend(train_rows)
        test_idx.extend(test_rows)

df_train = df_high.loc[train_idx].copy()
df_test = df_high.loc[test_idx].copy()

print(f"✓ Train set: {len(df_train)} interactions (80%)")
print(f"✓ Test set: {len(df_test)} interactions (20%) - 用于贝叶斯优化评估")

# ==========================
# 4️⃣ 构建URM矩阵
# ==========================
user_id_map = {uid: idx for idx, uid in enumerate(high_users)}

df_train["row_mapped"] = df_train["row"].map(user_id_map)
URM_train = csr_matrix(
    (np.ones(len(df_train)), (df_train["row_mapped"], df_train["col"])),
    shape=(n_high_users, n_items),
)

df_test["row_mapped"] = df_test["row"].map(user_id_map)
URM_test = csr_matrix(
    (np.ones(len(df_test)), (df_test["row_mapped"], df_test["col"])),
    shape=(n_high_users, n_items),
)

print(f"✓ URM_train shape: {URM_train.shape}, nnz: {URM_train.nnz}")
print(f"✓ URM_test shape: {URM_test.shape}, nnz: {URM_test.nnz}")

# ==========================
# 5️⃣ 准备测试集数据
# ==========================
user_train_items = df_train.groupby("row_mapped")["col"].apply(set).to_dict()
test_user_items = df_test.groupby("row_mapped")["col"].apply(set).to_dict()
test_user_ids = list(test_user_items.keys())

# ==========================
# 6️⃣ 模型映射和搜索空间定义
# ==========================
model_classes = {
    "EASE": EASE_R_Recommender,
    "SLIM": SLIMElasticNetRecommender,
    "ItemKNN": ItemKNNCFRecommender,
    "Graph": P3alphaRecommender,
}

search_spaces = {
    "EASE": {"l2_norm": Real(10, 600, prior="log-uniform")},
    "SLIM": {
        "topK": Integer(50, 500),
        "l1_ratio": Real(1e-6, 0.1, prior="log-uniform"),
    },
    "ItemKNN": {"topK": Integer(10, 300), "shrink": Integer(0, 100)},
    "Graph": {"alpha": Real(0.5, 1.6), "topK": Integer(50, 500)},
}


# ==========================
# 7️⃣ 贝叶斯优化函数
# ==========================
def optimize_model_bayesian(model_name, model_class, search_space):
    print(f"\n🔍 Starting Bayesian optimization for {model_name}...")
    try:
        evaluator_validation = EvaluatorHoldout(
            URM_test, cutoff_list=[20], exclude_seen=True
        )
        bayesian_search = SearchBayesianSkopt(
            recommender_class=model_class,
            evaluator_validation=evaluator_validation,
            verbose=True,
        )
        recommender_input_args = SearchInputRecommenderArgs(
            CONSTRUCTOR_POSITIONAL_ARGS=[URM_train],
            CONSTRUCTOR_KEYWORD_ARGS={},
            FIT_POSITIONAL_ARGS=[],
            FIT_KEYWORD_ARGS={},
        )
        bayesian_search.search(
            recommender_input_args=recommender_input_args,
            hyperparameter_search_space=search_space,
            metric_to_optimize="RECALL",
            cutoff_to_optimize=20,
            n_cases=25,
            n_random_starts=8,
            output_folder_path=os.path.join(log_dir, "bayesian_results"),
            output_file_name_root=f"{model_name}_high",
            save_model="best",
            save_metadata=True,
        )
        best_params = getattr(
            bayesian_search,
            "best_parameters",
            bayesian_search.metadata_dict.get("hyperparameters_best", {}),
        )
        best_model = model_class(URM_train)
        best_model.fit(**best_params)
        evaluator_test = EvaluatorHoldout(URM_test, cutoff_list=[20], exclude_seen=True)
        results, _ = evaluator_test.evaluateRecommender(best_model)
        test_score = results.loc[20]["RECALL"]
        print(f"✅ {model_name} optimization done! Test Recall@20: {test_score:.4f}")
        return best_params, test_score
    except Exception as e:
        print(f"❌ Error optimizing {model_name}: {str(e)}")
        import traceback

        traceback.print_exc()
        return None, 0


# ==========================
# 8️⃣ 执行贝叶斯优化
# ==========================
optimized_params = {}
model_scores = {}

for model_name in ["EASE", "SLIM", "ItemKNN", "Graph"]:
    model_class = model_classes[model_name]
    search_space = search_spaces[model_name]
    best_params, test_score = optimize_model_bayesian(
        model_name, model_class, search_space
    )
    if best_params:
        optimized_params[model_name] = best_params
        model_scores[model_name] = test_score
    else:
        print(f"⚠️ Using default parameters for {model_name}")
        default_params = {
            "EASE": {"l2_norm": 500},
            "SLIM": {"topK": 300, "l1_ratio": 0.001},
            "ItemKNN": {"topK": 150, "shrink": 5},
            "Graph": {"topK": 300, "alpha": 0.7},
        }
        optimized_params[model_name] = default_params[model_name]
        model_scores[model_name] = 0

# ==========================
# 9️⃣ 动态融合训练
# ==========================
print("\n" + "=" * 80)
print("TRAINING FINAL DYNAMIC FUSION MODEL")
print("=" * 80)

URM_train_full = URM_train
user_train_full_items = user_train_items

# 初始化分数字典
user_item_scores = {uid: defaultdict(float) for uid in test_user_ids}

# 融合权重采用单算法 Recall@20
total_recall = sum(model_scores.values())
dynamic_weights = {
    k: (v / total_recall if total_recall > 0 else 1 / len(model_scores))
    for k, v in model_scores.items()
}

for model_name, model_class in model_classes.items():
    params = optimized_params.get(model_name, {})
    weight = dynamic_weights.get(model_name, 1.0)
    if weight <= 0:
        continue

    print(f"Training {model_name} with optimized parameters and weight {weight:.4f}...")
    try:
        model = model_class(URM_train_full)
        model.fit(**params)
        for uid in test_user_ids:
            train_items = user_train_full_items.get(uid, set())
            top_items, scores = model.recommend(uid, cutoff=200, return_scores=True)
            scores = np.nan_to_num(scores, nan=0.0)
            for item, score in zip(top_items, scores):
                if item in train_items:
                    continue
                user_item_scores[uid][item] += score * weight
    except Exception as e:
        print(f"Error training {model_name}: {e}")

# ==========================
# 🔟 生成最终推荐并评估
# ==========================
pred_dict = {}
for uid, item_score_dict in user_item_scores.items():
    sorted_items = sorted(item_score_dict.items(), key=lambda x: x[1], reverse=True)
    pred_dict[uid] = [item for item, _ in sorted_items[:20]]

# 计算融合 Recall@20
recalls = []
for uid, true_items in test_user_items.items():
    recommended = set(pred_dict.get(uid, []))
    hits = len(recommended & true_items)
    recall = hits / len(true_items) if len(true_items) > 0 else 0
    recalls.append(recall)
mean_recall = np.mean(recalls) if recalls else 0
print(f"\n✅ Final Dynamic Fusion Recall@20: {mean_recall:.4f}")

# ==========================
# 保存推荐和总结
# ==========================
rec_df = pd.DataFrame(
    [[uid, " ".join(map(str, pred_dict.get(uid, [])))] for uid in test_user_ids],
    columns=["user_id", "recommendations"],
)
rec_file = os.path.join(log_dir, "final_dynamic_fusion_recommendations.csv")
rec_df.to_csv(rec_file, index=False)
print(f"✓ Recommendations saved to: {rec_file}")

summary = {
    "timestamp": datetime.datetime.now().isoformat(),
    "n_users": n_high_users,
    "n_items": n_items,
    "train_interactions": URM_train.nnz,
    "test_interactions": URM_test.nnz,
    "optimized_parameters": optimized_params,
    "model_scores": model_scores,
    "dynamic_weights": dynamic_weights,
    "final_fusion_recall": mean_recall,
}
summary_file = os.path.join(log_dir, "dynamic_fusion_summary.json")
with open(summary_file, "w") as f:
    json.dump(summary, f, indent=2, default=str)
print(f"✓ Optimization summary saved to: {summary_file}")

print("=" * 80)
print("✅ DYNAMIC FUSION BAYESIAN OPTIMIZATION COMPLETED SUCCESSFULLY!")
print("=" * 80)
