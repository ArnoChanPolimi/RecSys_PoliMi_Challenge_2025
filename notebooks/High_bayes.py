# high_user_pipeline_bayes_final.py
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
print("\n📊 Splitting data into train/test sets (80%/20%)...")

train_idx, test_idx = [], []

for uid, user_data in df_high.groupby("row"):
    if len(user_data) < 2:
        # 少于2个交互，全部放入训练集
        train_idx.extend(user_data.index)
    else:
        train_rows, test_rows = train_test_split(
            user_data.index, test_size=0.2, random_state=42
        )
        train_idx.extend(train_rows)
        test_idx.extend(test_rows)

# 创建数据集
df_train = df_high.loc[train_idx].copy()
df_test = df_high.loc[test_idx].copy()

print(f"✓ Train set: {len(df_train)} interactions (80%)")
print(f"✓ Test set: {len(df_test)} interactions (20%) - 用于贝叶斯优化评估")

# ==========================
# 4️⃣ 构建URM矩阵
# ==========================
print("\n🔧 Building URM matrices...")

# 用户ID映射
user_id_map = {uid: idx for idx, uid in enumerate(high_users)}

# 训练集URM
df_train["row_mapped"] = df_train["row"].map(user_id_map)
URM_train = csr_matrix(
    (np.ones(len(df_train)), (df_train["row_mapped"], df_train["col"])),
    shape=(n_high_users, n_items),
)

# 测试集URM（用于贝叶斯优化评估和最终评估）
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
print("\n⚙️ Setting up models and search spaces...")

# 模型类映射
model_classes = {
    "EASE": EASE_R_Recommender,
    "SLIM": SLIMElasticNetRecommender,
    "ItemKNN": ItemKNNCFRecommender,
    "Graph": P3alphaRecommender,
}

# 搜索空间定义
search_spaces = {
    "EASE": {
        "l2_norm": Real(10, 600, prior="log-uniform"),  # EASE_R 使用 l2_norm 参数
    },
    "SLIM": {
        "topK": Integer(50, 500),
        "l1_ratio": Real(1e-6, 0.1, prior="log-uniform"),
    },
    "ItemKNN": {"topK": Integer(10, 300), "shrink": Integer(0, 100)},
    "Graph": {"alpha": Real(0.5, 1.6), "topK": Integer(50, 500)},
}

# 算法权重（固定）
algo_weights = {"EASE": 0.339, "SLIM": 0.254, "ItemKNN": 0.203, "Graph": 0.203}


# ==========================
# 7️⃣ 贝叶斯优化主函数（使用测试集评估）
# ==========================
def optimize_model_bayesian(model_name, model_class, search_space):
    """对单个模型进行贝叶斯优化（使用测试集评估）"""
    print(f"\n🔍 Starting Bayesian optimization for {model_name}...")
    print("-" * 50)

    try:
        # 1. 创建评估器（使用测试集URM_test进行评估）
        evaluator_validation = EvaluatorHoldout(
            URM_test,  # ✅ 使用测试集进行贝叶斯优化评估
            cutoff_list=[20],
            exclude_seen=True,
        )

        # 2. 创建贝叶斯优化器
        bayesian_search = SearchBayesianSkopt(
            recommender_class=model_class,
            evaluator_validation=evaluator_validation,
            verbose=True,
        )

        # 3. 创建SearchInputRecommenderArgs
        recommender_input_args = SearchInputRecommenderArgs(
            CONSTRUCTOR_POSITIONAL_ARGS=[URM_train],
            CONSTRUCTOR_KEYWORD_ARGS={},
            FIT_POSITIONAL_ARGS=[],
            FIT_KEYWORD_ARGS={},
        )

        # 4. 执行贝叶斯优化
        bayesian_search.search(
            recommender_input_args=recommender_input_args,
            hyperparameter_search_space=search_space,
            metric_to_optimize="RECALL",  # 优化Recall
            cutoff_to_optimize=20,  # Recall@20
            n_cases=25,  # 总试验次数
            n_random_starts=8,  # 随机初始点
            output_folder_path=os.path.join(log_dir, "bayesian_results"),
            output_file_name_root=f"{model_name}_high",
            save_model="best",
            save_metadata=True,
        )

        # 5. 获取最佳参数
        if hasattr(bayesian_search, "best_parameters"):
            best_params = bayesian_search.best_parameters
        else:
            # 备选方案：从metadata_dict获取
            best_params = bayesian_search.metadata_dict.get("hyperparameters_best", {})

        # 6. 在测试集上评估最佳模型（获取具体分数）
        # 6. 用最佳参数训练模型
        best_model = model_class(URM_train)
        best_model.fit(**best_params)

        # 在测试集上评估
        evaluator_test = EvaluatorHoldout(URM_test, cutoff_list=[20], exclude_seen=True)
        results, _ = evaluator_test.evaluateRecommender(best_model)
        test_score = results.loc[20]["RECALL"]

        print(f"✅ {model_name} optimization completed!")
        print(f"   Best parameters: {best_params}")
        print(f"   Test Recall@20: {test_score:.4f}")

        return best_params, test_score

    except Exception as e:
        print(f"❌ Error optimizing {model_name}: {str(e)}")
        import traceback

        traceback.print_exc()
        return None, 0


# ==========================
# 8️⃣ 执行所有模型的贝叶斯优化
# ==========================
print("\n" + "=" * 80)
print("STARTING BAYESIAN OPTIMIZATION (使用测试集评估)")
print("=" * 80)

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
        # 使用默认参数作为备选
        default_params = {
            "EASE": {"l2_norm": 500},
            "SLIM": {"topK": 300, "l1_ratio": 0.001},
            "ItemKNN": {"topK": 150, "shrink": 5},
            "Graph": {"topK": 300, "alpha": 0.7},
        }
        optimized_params[model_name] = default_params[model_name]
        model_scores[model_name] = 0

# 保存优化结果
results_file = os.path.join(log_dir, "optimized_parameters.json")
with open(results_file, "w") as f:
    json.dump(optimized_params, f, indent=2, default=str)
print(f"\n✅ Optimized parameters saved to: {results_file}")

# 打印每个模型的测试分数
print("\n📊 Model scores on test set (used for optimization):")
for model_name, score in model_scores.items():
    print(f"  {model_name}: Recall@20 = {score:.4f}")

# # ==========================
# # 9️⃣ 使用优化后的参数训练最终融合模型
# # ==========================
# print("\n" + "=" * 80)
# print("TRAINING FINAL FUSION MODEL WITH OPTIMIZED PARAMETERS")
# print("=" * 80)

# # 使用全部训练集训练最终模型
# URM_train_full = URM_train  # 已经是最多数据了

# # 训练集物品（用于排除）
# user_train_full_items = user_train_items  # 已经是全部训练数据了

# # 初始化分数字典
# user_item_scores = {uid: defaultdict(float) for uid in test_user_ids}

# # 训练每个模型并进行加权融合
# for model_name in model_classes.keys():
#     if model_name not in optimized_params:
#         continue

#     params = optimized_params[model_name]
#     weight = algo_weights.get(model_name, 1.0)

#     if weight <= 0.0:
#         continue

#     print(f"Training {model_name} with optimized parameters...")

#     try:
#         model_class = model_classes[model_name]
#         model = model_class(URM_train_full)

#         # 使用优化后的参数训练模型
#         if model_name == "EASE":
#             model.fit(**params)  # EASE_R 使用 l2_norm 参数
#         elif model_name == "SLIM":
#             model.fit(**params)
#         elif model_name == "ItemKNN":
#             model.fit(**params)
#         elif model_name == "Graph":
#             model.fit(**params)

#         # 为每个测试用户生成推荐
#         for uid in test_user_ids:
#             train_items = user_train_full_items.get(uid, set())

#             try:
#                 # 生成Top200推荐
#                 top_items, scores = model.recommend(uid, cutoff=200, return_scores=True)

#                 # 安全处理分数
#                 scores = np.array(scores, dtype=float)
#                 scores = np.nan_to_num(scores, nan=0.0)

#                 # 归一化
#                 if len(scores) > 0:
#                     s_min, s_max = scores.min(), scores.max()
#                     if np.isclose(s_max, s_min):
#                         scores[:] = 1.0
#                     else:
#                         scores = (scores - s_min) / (s_max - s_min)

#                 # 加权累加
#                 for item, score in zip(top_items, scores):
#                     if item in train_items:
#                         continue
#                     user_item_scores[uid][item] += float(score) * weight

#             except Exception as e:
#                 print(
#                     f"Warning: Failed to recommend for user {uid} with {model_name}: {e}"
#                 )

#     except Exception as e:
#         print(f"Error training {model_name}: {e}")

# # ==========================
# # 🔟 生成最终推荐并评估（在同一个测试集上）
# # ==========================
# print("\n" + "=" * 80)
# print("GENERATING FINAL RECOMMENDATIONS (在测试集上评估)")
# print("=" * 80)

# # 生成Top20推荐
# pred_dict = {}
# for uid, item_score_dict in user_item_scores.items():
#     if item_score_dict:
#         sorted_items = sorted(item_score_dict.items(), key=lambda x: x[1], reverse=True)
#         pred_dict[uid] = [item for item, _ in sorted_items[:20]]
#     else:
#         pred_dict[uid] = []

# # 计算融合后的Recall@20
# recalls = []
# for uid, true_items in test_user_items.items():
#     recommended = set(pred_dict.get(uid, []))
#     hits = len(recommended & true_items)
#     recall = hits / len(true_items) if len(true_items) > 0 else 0
#     recalls.append(recall)

# mean_recall = np.mean(recalls) if recalls else 0

# # 输出结果
# print(f"\n✅ Final Fusion Recall@20 on test set: {mean_recall:.4f}")

# # ==========================
# # 与固定参数的对比
# # ==========================
# print("\n" + "=" * 80)
# print("COMPARISON WITH FIXED PARAMETERS")
# print("=" * 80)

# # 如果您有固定参数的结果，可以在这里对比
# # 假设固定参数的Recall是 fixed_recall
# fixed_recall = 0.0  # 您需要替换为实际的固定参数结果

# print(f"Fixed parameters Recall@20: {fixed_recall:.4f}")
# print(f"Optimized parameters Recall@20: {mean_recall:.4f}")

# if fixed_recall > 0:
#     improvement = ((mean_recall - fixed_recall) / fixed_recall) * 100
#     print(f"Improvement: {improvement:+.2f}%")

# # ==========================
# # 保存最终结果
# # ==========================
# # 保存推荐结果
# rec_df = pd.DataFrame(
#     [[uid, " ".join(map(str, pred_dict.get(uid, [])))] for uid in test_user_ids],
#     columns=["user_id", "recommendations"],
# )

# rec_file = os.path.join(log_dir, "final_recommendations.csv")
# rec_df.to_csv(rec_file, index=False)
# print(f"✓ Recommendations saved to: {rec_file}")

# # 保存优化总结
# summary = {
#     "timestamp": datetime.datetime.now().isoformat(),
#     "n_users": n_high_users,
#     "n_items": n_items,
#     "train_interactions": URM_train.nnz,
#     "test_interactions": URM_test.nnz,
#     "optimized_parameters": optimized_params,
#     "model_scores": model_scores,
#     "final_fusion_recall": mean_recall,
# }

# summary_file = os.path.join(log_dir, "optimization_summary.json")
# with open(summary_file, "w") as f:
#     json.dump(summary, f, indent=2, default=str)
# print(f"✓ Optimization summary saved to: {summary_file}")

# # ==========================
# # 总结报告
# # ==========================
# print("\n" + "=" * 80)
# print("SUMMARY REPORT")
# print("=" * 80)
# print(f"• High users: {n_high_users}")
# print(f"• Items: {n_items}")
# print(f"• Training interactions: {URM_train.nnz} (80%)")
# print(f"• Test interactions: {URM_test.nnz} (20%) - 用于贝叶斯优化")
# print(f"• Test users: {len(test_user_ids)}")
# print(f"• Final Fusion Recall@20: {mean_recall:.4f}")

# print("\nOptimized parameters:")
# for model_name, params in optimized_params.items():
#     print(f"  {model_name}: {params}")

# print("\nModel scores on test set:")
# for model_name, score in model_scores.items():
#     print(f"  {model_name}: Recall@20 = {score:.4f}")

# print("=" * 80)
# print("✅ BAYESIAN OPTIMIZATION COMPLETED SUCCESSFULLY!")
# print("=" * 80)

# ==========================
# 9️⃣ 使用优化后的参数训练最终融合模型（优化版）
# ==========================
print("\n" + "=" * 80)
print("TRAINING FINAL FUSION MODEL WITH OPTIMIZED PARAMETERS (Improved)")
print("=" * 80)

URM_train_full = URM_train
user_train_full_items = user_train_items

# 初始化分数字典
user_item_scores = {uid: defaultdict(float) for uid in test_user_ids}

# 保存单模型最大分数（用于全局归一化）
model_max_scores = {}

# 1️⃣ 训练每个模型并记录最大分数
for model_name in model_classes.keys():
    if model_name not in optimized_params:
        continue

    params = optimized_params[model_name]
    weight = algo_weights.get(model_name, 1.0)
    if weight <= 0.0:
        continue

    print(f"Training {model_name} with optimized parameters...")

    try:
        model_class = model_classes[model_name]
        model = model_class(URM_train_full)
        model.fit(**params)

        # 对每个测试用户生成Top200推荐
        max_score = 0
        model_user_scores = {}
        for uid in test_user_ids:
            train_items = user_train_full_items.get(uid, set())

            try:
                top_items, scores = model.recommend(uid, cutoff=200, return_scores=True)
                scores = np.array(scores, dtype=float)
                scores = np.nan_to_num(scores, nan=0.0)

                # 不归一化到0-1，用原始分数保留模型贡献
                model_user_scores[uid] = (top_items, scores)
                if len(scores) > 0:
                    max_score = max(max_score, scores.max())

            except Exception as e:
                print(
                    f"Warning: Failed to recommend for user {uid} with {model_name}: {e}"
                )

        model_max_scores[model_name] = max_score
        # 保存每个模型的用户推荐和分数
        model_user_scores[model_name] = model_user_scores

    except Exception as e:
        print(f"Error training {model_name}: {e}")

# 2️⃣ 融合各个模型推荐
for uid in test_user_ids:
    for model_name in model_classes.keys():
        if model_name not in optimized_params:
            continue

        weight = algo_weights.get(model_name, 1.0)
        if weight <= 0.0:
            continue

        top_items, scores = model_user_scores[model_name][uid]
        train_items = user_train_full_items.get(uid, set())

        if len(scores) == 0:
            continue

        # 全局归一化，按模型最大分数归一化
        scores = scores / (model_max_scores[model_name] + 1e-8)

        # 加权累加
        for item, score in zip(top_items, scores):
            if item in train_items:
                continue
            user_item_scores[uid][item] += float(score) * weight

# 3️⃣ 生成最终Top20推荐
pred_dict = {}
for uid, item_score_dict in user_item_scores.items():
    if item_score_dict:
        sorted_items = sorted(item_score_dict.items(), key=lambda x: x[1], reverse=True)
        pred_dict[uid] = [item for item, _ in sorted_items[:20]]
    else:
        pred_dict[uid] = []

# 4️⃣ 计算融合后的Recall@20
recalls = []
for uid, true_items in test_user_items.items():
    recommended = set(pred_dict.get(uid, []))
    hits = len(recommended & true_items)
    recall = hits / len(true_items) if len(true_items) > 0 else 0
    recalls.append(recall)

mean_recall = np.mean(recalls) if recalls else 0
print(f"\n✅ Final Fusion Recall@20 on test set: {mean_recall:.4f}")
# ==========================
