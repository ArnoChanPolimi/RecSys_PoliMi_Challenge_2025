# notebooks\P3alpha_pipeline.py
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
P3alpha_optimized.py
基于数据分析的P3alpha优化版本
"""

import sys
import os
import logging
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, lil_matrix
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import datetime

# ==========================
# Fix NumPy compatibility issues
# ==========================
if not hasattr(np, "in1d"):
    try:
        from numpy.lib.arraysetops import in1d

        np.in1d = in1d
        print(f"Imported in1d from numpy.lib.arraysetops")
    except ImportError:
        np.in1d = np.isin
        print(f"Using np.isin as replacement for np.in1d")

if not hasattr(np, "asscalar"):
    np.asscalar = lambda x: x.item()

# ==========================
# Set project root to Python path
# ==========================
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
sys.path.append(project_root)

# ==========================
# 导入P3alpha推荐器
# ==========================
from Recommenders.GraphBased.P3alphaRecommender import P3alphaRecommender
from HyperparameterTuning.SearchBayesianSkopt import SearchBayesianSkopt
from Evaluation.Evaluator import EvaluatorHoldout
from HyperparameterTuning.SearchAbstractClass import SearchInputRecommenderArgs

# ==========================
# Logging configuration
# ==========================
log_dir = os.path.join(project_root, "log")
os.makedirs(log_dir, exist_ok=True)

logging.basicConfig(
    filename=os.path.join(log_dir, "P3alpha_optimized.log"),
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# ==========================
# 1. Load data with analysis
# ==========================
logger.info("===== 1. Loading data with analysis =====")
print("=" * 60)
print("数据加载与统计分析")
print("=" * 60)

train_csv = "data/data_train.csv"
target_users_csv = "data/data_target_users_test.csv"

try:
    df_train = pd.read_csv(train_csv)
    logger.info(f"Training data loaded successfully, shape={df_train.shape}")
    print(f"✓ 训练数据加载成功: {df_train.shape} 行")
except Exception as e:
    logger.exception(f"Failed to load training data: {e}")
    print(f"✗ 加载训练数据失败: {e}")
    raise

try:
    df_target_users = pd.read_csv(target_users_csv)
    logger.info(f"Target users data loaded successfully, shape={df_target_users.shape}")
    print(f"✓ 目标用户数据加载成功: {df_target_users.shape} 行")
except Exception as e:
    logger.exception(f"Failed to load target users data: {e}")
    print(f"✗ 加载目标用户数据失败: {e}")
    raise

# 详细的数据分析
n_users = df_train["row"].max() + 1
n_items = df_train["col"].max() + 1
total_interactions = len(df_train)

print(f"\n📊 数据统计:")
print(f"  用户数: {n_users}")
print(f"  物品数: {n_items}")
print(f"  总交互数: {total_interactions:,}")
print(f"  平均每个用户交互数: {total_interactions / n_users:.2f}")

# 用户活跃度分析
user_interaction_counts = df_train.groupby("row").size()
user_stats = {
    "min": user_interaction_counts.min(),
    "max": user_interaction_counts.max(),
    "mean": user_interaction_counts.mean(),
    "median": user_interaction_counts.median(),
    "std": user_interaction_counts.std(),
}

print(f"\n👥 用户活跃度分析:")
print(f"  最少交互: {user_stats['min']} 次")
print(f"  最多交互: {user_stats['max']} 次")
print(f"  平均交互: {user_stats['mean']:.2f} 次")
print(f"  中位数: {user_stats['median']} 次")
print(f"  标准差: {user_stats['std']:.2f}")

# 物品流行度分析
item_interaction_counts = df_train.groupby("col").size()
item_stats = {
    "min": item_interaction_counts.min(),
    "max": item_interaction_counts.max(),
    "mean": item_interaction_counts.mean(),
    "median": item_interaction_counts.median(),
    "std": item_interaction_counts.std(),
}

print(f"\n🎯 物品流行度分析:")
print(f"  最少被交互: {item_stats['min']} 次")
print(f"  最多被交互: {item_stats['max']} 次")
print(f"  平均被交互: {item_stats['mean']:.2f} 次")
print(f"  中位数: {item_stats['median']} 次")
print(f"  标准差: {item_stats['std']:.2f}")

# 数据稀疏度
sparsity = 1 - (total_interactions / (n_users * n_items))
print(f"\n📈 数据稀疏度: {sparsity:.4%}")

logger.info(f"Number of users: {n_users}, Number of items: {n_items}")
logger.info(f"Total interactions: {total_interactions}")
logger.info(f"User statistics: {user_stats}")
logger.info(f"Item statistics: {item_stats}")
logger.info(f"Sparsity: {sparsity:.4%}")

# ==========================
# 2. 数据预处理：用户活跃度降权
# ==========================
logger.info("===== 2. Applying user activity weighting =====")
print("\n" + "=" * 60)
print("数据预处理：用户活跃度降权")
print("=" * 60)

# 计算用户活跃度分布
user_activity_counts = df_train.groupby("row").size().values
percentiles = np.percentile(user_activity_counts, [25, 50, 75, 90, 95, 99])
print(f"用户活跃度百分位数:")
print(f"  25%: {percentiles[0]:.1f}")
print(f"  50%: {percentiles[1]:.1f} (中位数)")
print(f"  75%: {percentiles[2]:.1f}")
print(f"  90%: {percentiles[3]:.1f}")
print(f"  95%: {percentiles[4]:.1f}")
print(f"  99%: {percentiles[5]:.1f}")

# 定义降权策略：过度活跃的用户降权
# 思路：对超过一定阈值的用户进行降权，防止他们主导相似度计算
high_activity_threshold = percentiles[3]  # 使用90%分位数作为阈值
high_activity_users = np.where(user_activity_counts > high_activity_threshold)[0]
print(
    f"\n过度活跃用户（>{high_activity_threshold:.1f}次交互）: {len(high_activity_users)} 个 ({len(high_activity_users)/n_users*100:.1f}%)"
)

# 创建用户权重数组
user_weights = np.ones(n_users)
# 对过度活跃用户降权（给予0.7的权重）
user_weights[high_activity_users] = 0.7

# 构建带权重的URM
URM_all = csr_matrix(
    (
        np.ones(len(df_train)) * user_weights[df_train["row"].values],
        (df_train["row"], df_train["col"]),
    ),
    shape=(n_users, n_items),
)
logger.info(f"URM_all built with user weighting, non-zero elements={URM_all.nnz}")
print(f"✓ 带权重的URM构建完成: {URM_all.nnz} 个非零元素")
print(f"  - {len(high_activity_users)} 个过度活跃用户被降权(权重=0.7)")

# ==========================
# 3. 计算物品流行度惩罚矩阵
# ==========================
logger.info("===== 3. Calculating item popularity penalty =====")
print("\n" + "=" * 60)
print("物品流行度惩罚计算")
print("=" * 60)

# 计算全局物品流行度（用于后续的惩罚）
global_item_popularity = np.array(URM_all.sum(axis=0)).flatten()
median_popularity = np.median(global_item_popularity)
mean_popularity = np.mean(global_item_popularity)

print(f"物品流行度统计:")
print(f"  最小值: {global_item_popularity.min()}")
print(f"  最大值: {global_item_popularity.max()}")
print(f"  平均值: {mean_popularity:.2f}")
print(f"  中位数: {median_popularity:.2f}")


# 定义流行度惩罚函数
def calculate_popularity_penalty(popularity, penalty_strength=0.3, median=None):
    """
    计算流行度惩罚因子
    - 高流行度物品惩罚更重
    - 低流行度物品基本不惩罚
    """
    if median is None:
        median = np.median(popularity)

    # 标准化流行度
    pop_norm = popularity / popularity.max()

    # 惩罚因子：流行度超过中位数的给予惩罚
    penalty = np.ones_like(popularity)
    above_median = popularity > median
    if np.any(above_median):
        # 惩罚公式：惩罚因子 = 1 / (1 + penalty_strength * (pop/median - 1))
        excess_ratio = popularity[above_median] / median
        penalty[above_median] = 1.0 / (1.0 + penalty_strength * (excess_ratio - 1))

    return penalty


# 计算惩罚因子
penalty_factor = calculate_popularity_penalty(
    global_item_popularity, penalty_strength=0.3, median=median_popularity
)

print(f"\n流行度惩罚应用:")
print(f"  惩罚强度: 0.3")
print(f"  中位数阈值: {median_popularity:.2f}")
print(f"  受到惩罚的物品数: {np.sum(global_item_popularity > median_popularity)}")
print(f"  平均惩罚因子: {penalty_factor.mean():.3f}")

# ==========================
# 4. Split train/validation sets (by user) with penalty
# ==========================
logger.info("===== 4. Splitting train/validation sets with penalty =====")
print("\n" + "=" * 60)
print("训练集/验证集分割")
print("=" * 60)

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

print(f"分割统计:")
print(f"  训练集交互数: {len(df_train_split):,}")
print(f"  验证集交互数: {len(df_val_split):,}")
print(
    f"  分割比例: {len(df_train_split)/len(df_train)*100:.1f}% / {len(df_val_split)/len(df_train)*100:.1f}%"
)

# 构建URM时应用用户权重和物品惩罚
URM_train = csr_matrix(
    (
        np.ones(len(df_train_split)) * user_weights[df_train_split["row"].values],
        (df_train_split["row"], df_train_split["col"]),
    ),
    shape=(n_users, n_items),
)
URM_val = csr_matrix(
    (np.ones(len(df_val_split)), (df_val_split["row"], df_val_split["col"])),
    shape=(n_users, n_items),
)


# 对训练集应用物品流行度惩罚
def apply_item_penalty_to_urm(urm, penalty_factor):
    """应用物品惩罚到URM"""
    # 创建对角惩罚矩阵
    penalty_diag = lil_matrix((urm.shape[1], urm.shape[1]))
    penalty_diag.setdiag(penalty_factor)
    penalty_diag = penalty_diag.tocsr()

    # 应用惩罚：URM * 惩罚矩阵
    urm_penalized = urm.dot(penalty_diag)
    return urm_penalized


URM_train_penalized = apply_item_penalty_to_urm(URM_train, penalty_factor)
logger.info(
    f"Train/validation split completed, train={URM_train.nnz}, validation={URM_val.nnz}"
)
print(f"✓ 数据分割完成: 训练集 {URM_train.nnz} 交互, 验证集 {URM_val.nnz} 交互")
print(f"✓ 训练集已应用物品流行度惩罚")

# ==========================
# 5. Setup evaluator with stratified sampling
# ==========================
logger.info("===== 5. Setting up evaluator with stratified sampling =====")
print("\n" + "=" * 60)
print("评估器设置（分层抽样）")
print("=" * 60)

cutoff_list = [20]

# 使用分层抽样确保评估的全面性
val_users_with_interactions = np.where(URM_val.sum(axis=1).A1 > 0)[0]
total_users_with_interactions = len(val_users_with_interactions)

if total_users_with_interactions > 0:
    # 获取验证集用户的交互次数
    user_interaction_counts_val = np.array(URM_val.sum(axis=1)).flatten()[
        val_users_with_interactions
    ]

    # 按交互次数分层
    # 分为4层：低活跃度、中低活跃度、中高活跃度、高活跃度
    percentiles = np.percentile(user_interaction_counts_val, [25, 50, 75])

    sampled_users = []
    layer_labels = ["低活跃度", "中低活跃度", "中高活跃度", "高活跃度"]

    print(f"分层抽样策略:")

    for i in range(4):
        if i == 0:
            # 第一层：0-25%分位数
            mask = user_interaction_counts_val <= percentiles[0]
        elif i == 1:
            # 第二层：25-50%分位数
            mask = (user_interaction_counts_val > percentiles[0]) & (
                user_interaction_counts_val <= percentiles[1]
            )
        elif i == 2:
            # 第三层：50-75%分位数
            mask = (user_interaction_counts_val > percentiles[1]) & (
                user_interaction_counts_val <= percentiles[2]
            )
        else:
            # 第四层：75-100%分位数
            mask = user_interaction_counts_val > percentiles[2]

        users_in_layer = val_users_with_interactions[mask]
        layer_size = len(users_in_layer)

        # 从每层抽样500个用户（如果层内用户足够）
        sample_per_layer = min(500, layer_size)

        if layer_size > 0:
            np.random.seed(42)
            if layer_size > sample_per_layer:
                sampled = np.random.choice(
                    users_in_layer, size=sample_per_layer, replace=False
                )
            else:
                sampled = users_in_layer

            sampled_users.extend(sampled)

            print(f"  {layer_labels[i]}: {layer_size} 用户 → 抽样 {len(sampled)} 个")

    sampled_users = np.array(sampled_users)
    SAMPLE_SIZE = len(sampled_users)

    print(f"\n总抽样用户数: {SAMPLE_SIZE}")

    # Create ignore_users list (ignore all users except sampled ones)
    all_users = np.arange(URM_val.shape[0])
    ignore_users = np.setdiff1d(all_users, sampled_users)

    logger.info(f"Stratified sampled {SAMPLE_SIZE} users for evaluation")

    evaluator_validation = EvaluatorHoldout(
        URM_val,
        cutoff_list=cutoff_list,
        exclude_seen=True,
        ignore_users=ignore_users.tolist(),
        verbose=False,
    )
else:
    logger.info(
        f"Evaluating all {total_users_with_interactions} users with interactions"
    )
    evaluator_validation = EvaluatorHoldout(
        URM_val, cutoff_list=cutoff_list, exclude_seen=True, verbose=False
    )

logger.info("Using stratified evaluator for validation set evaluation")
print(
    f"✓ 评估器设置完成: 使用 {SAMPLE_SIZE if 'SAMPLE_SIZE' in locals() else total_users_with_interactions} 个用户进行评估"
)

# ==========================
# 6. Enhanced Bayesian search with focused parameter space
# ==========================
logger.info("===== 6. Enhanced Bayesian search with focused parameter space =====")
print("\n" + "=" * 60)
print("增强的贝叶斯超参数搜索")
print("=" * 60)

from skopt.space import Integer, Real, Categorical

# 基于之前的结果(Recall@20=0.2309, topK=155, alpha=0.9)定义更精确的搜索空间
# 原则：在好的参数附近进行精细搜索

print("基于历史最佳参数优化搜索空间:")
print(f"  历史最佳: topK=155, alpha=0.9")
print(f"  搜索策略: 在历史最佳附近进行精细搜索")

# 定义精细搜索空间
hyperparameter_search_space = {
    "topK": Integer(100, 250, prior="uniform"),  # 围绕155进行搜索
    "alpha": Real(0.8, 0.99, prior="uniform"),  # 高alpha区域，强调图传播
    "normalize_similarity": Categorical([True]),  # 固定为True，基于历史结果
}

print(f"\n超参数搜索空间:")
print(f"  topK: 100-250 (均匀分布)")
print(f"  alpha: 0.8-0.99 (均匀分布)")
print(f"  normalize_similarity: True (固定)")

# Use Bayesian search with evaluator
bayes_search = SearchBayesianSkopt(
    P3alphaRecommender,
    evaluator_validation=evaluator_validation,
    verbose=True,
)

logger.info("Starting enhanced Bayesian search...")
print("\n开始增强贝叶斯搜索...")

# 使用惩罚后的训练集
recommender_input_args = SearchInputRecommenderArgs(
    CONSTRUCTOR_POSITIONAL_ARGS=[URM_train_penalized],  # 使用惩罚后的训练集
    CONSTRUCTOR_KEYWORD_ARGS={},
    FIT_POSITIONAL_ARGS=[],
    FIT_KEYWORD_ARGS={},
)

# Create temp output directory
tmp_output_dir = "tmp/log"
os.makedirs(tmp_output_dir, exist_ok=True)

# 增加搜索次数以获得更好的结果
print(f"搜索配置: {25} 个参数组合, {10} 个随机起点")

# Call Bayesian search
bayes_search.search(
    recommender_input_args=recommender_input_args,
    hyperparameter_search_space=hyperparameter_search_space,
    metric_to_optimize="RECALL",
    cutoff_to_optimize=20,
    n_cases=25,  # 增加搜索点
    n_random_starts=10,  # 增加随机起始点
    output_folder_path=tmp_output_dir + os.sep,
    output_file_name_root="P3alpha_Enhanced_BayesSearch",
    save_model="no",
    save_metadata=False,
)

# ==========================
# 6.5 提取最佳结果
# ==========================
print("\n" + "=" * 60)
print("贝叶斯搜索结果 - P3ALPHA增强版")
print("=" * 60)

best_recall_20 = 0
best_params = {}

# Safely get best parameters
try:
    if (
        hasattr(bayes_search, "metadata_dict")
        and bayes_search.metadata_dict
        and "hyperparameters_best" in bayes_search.metadata_dict
    ):
        best_params = bayes_search.metadata_dict["hyperparameters_best"]

        # Get Recall@20 for best parameters
        best_result = bayes_search.metadata_dict.get("result_on_validation_best", {})

        # 提取Recall@20 - 处理不同格式
        if isinstance(best_result, dict):
            # 方式1: best_result[20]["RECALL"]
            if 20 in best_result and isinstance(best_result[20], dict):
                best_recall_20 = best_result[20].get("RECALL", 0)
            # 方式2: best_result["20"]["RECALL"]
            elif "20" in best_result and isinstance(best_result["20"], dict):
                best_recall_20 = best_result["20"].get("RECALL", 0)
            # 方式3: 直接包含RECALL
            elif "RECALL" in best_result:
                best_recall_20 = best_result.get("RECALL", 0)

        logger.info(f"Bayesian search completed, best parameters: {best_params}")
        logger.info(f"Best Recall@20: {best_recall_20:.6f}")

        # 打印到控制台
        print(f"📊 最佳Recall@20: {best_recall_20:.6f}")
        print(f"⚙️  最佳参数: {best_params}")

    else:
        logger.warning("No valid parameters found in Bayesian search, using defaults")
        best_params = {"topK": 155, "alpha": 0.9, "normalize_similarity": True}
        print("⚠️  使用默认参数（基于历史最佳）")
        print(f"📊 Recall@20: {best_recall_20:.6f} (默认)")

except Exception as e:
    logger.warning(f"Error getting best parameters: {e}, using defaults")
    best_params = {"topK": 155, "alpha": 0.9, "normalize_similarity": True}
    print(f"❌ 错误: {e}")
    print("⚠️  使用默认参数")

print("=" * 60)

# ==========================
# 7. Full training with best parameters
# ==========================
logger.info("===== 7. Full training with best parameters =====")
print("\n" + "=" * 60)
print("完整训练（使用最佳参数）")
print("=" * 60)

# 合并训练集和验证集
URM_full = URM_train + URM_val

# 对完整数据集应用相同的预处理
print("对完整数据集应用预处理...")
# 1. 应用用户活跃度降权
URM_full_weighted = csr_matrix(
    (np.ones(URM_full.nnz) * user_weights[URM_full.nonzero()[0]], URM_full.nonzero()),
    shape=(n_users, n_items),
)

# 2. 应用物品流行度惩罚
URM_full_penalized = apply_item_penalty_to_urm(URM_full_weighted, penalty_factor)

print(f"完整数据集预处理完成:")
print(f"  原始交互数: {URM_full.nnz}")
print(f"  加权后交互数: {URM_full_weighted.nnz}")
print(f"  惩罚后交互数: {URM_full_penalized.nnz}")

try:
    print(f"\n开始训练最终模型...")
    final_model = P3alphaRecommender(URM_full_penalized, verbose=True)

    final_model.fit(
        topK=best_params.get("topK", 155),
        alpha=best_params.get("alpha", 0.9),
        normalize_similarity=best_params.get("normalize_similarity", True),
    )
    logger.info(f"Full training completed")
    print(f"✓ 完整训练完成")
except Exception as e:
    logger.exception(f"Full training error: {e}")
    print(f"✗ 完整训练失败: {e}")
    raise

# ==========================
# 8. Generate submission CSV with post-processing
# ==========================
output_dir = os.path.join(project_root, "data", "output_data")
os.makedirs(output_dir, exist_ok=True)

timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
submission_filename = (
    f"P3alpha_Enhanced_topK_{best_params.get('topK', 155)}_"
    f"alpha_{best_params.get('alpha', 0.9):.2f}_"
    f"{timestamp}.csv"
)
submission_path = os.path.join(output_dir, submission_filename)

logger.info(
    f"===== 8. Generating submission CSV with post-processing, path: {submission_path} ====="
)
print("\n" + "=" * 60)
print("生成提交文件（带后处理优化）")
print("=" * 60)

print("应用后处理优化:")
print("  1. 初始获取30个推荐")
print("  2. 根据分数和流行度重新排序")
print("  3. 选择最佳的20个推荐")

submission = []


# 后处理优化函数
def post_process_recommendations(
    model,
    user_id,
    cutoff=20,
    extra_candidates=10,
    diversity_weight=0.3,
    popularity_weight=0.2,
):
    """
    后处理推荐结果：
    1. 先获取更多候选（cutoff + extra_candidates）
    2. 根据原始分数、多样性和流行度重新排序
    3. 返回最佳的cutoff个物品
    """
    # 获取原始推荐和分数
    original_recommendations = model.recommend(
        user_id, cutoff=cutoff + extra_candidates
    )

    if len(original_recommendations) == 0:
        return []

    # 获取原始分数
    item_scores = model._compute_item_score([user_id])[0]
    original_scores = item_scores[original_recommendations]

    # 归一化原始分数
    if original_scores.max() > original_scores.min():
        normalized_scores = (original_scores - original_scores.min()) / (
            original_scores.max() - original_scores.min()
        )
    else:
        normalized_scores = np.ones_like(original_scores)

    # 获取物品流行度
    item_popularity = global_item_popularity[original_recommendations]

    # 归一化流行度（反向：流行度越低，得分越高）
    if item_popularity.max() > item_popularity.min():
        normalized_popularity = 1 - (item_popularity - item_popularity.min()) / (
            item_popularity.max() - item_popularity.min()
        )
    else:
        normalized_popularity = np.ones_like(item_popularity)

    # 计算综合得分
    # 公式：综合得分 = 原始分数 + 多样性权重 * (1 - 排名位置权重) + 流行度权重 * 归一化流行度
    final_scores = normalized_scores.copy()

    # 添加多样性奖励：前几个物品分数高，后面的降低（鼓励多样性）
    diversity_bonus = 1.0 - (
        np.arange(len(original_recommendations)) / len(original_recommendations)
    )
    final_scores += diversity_weight * diversity_bonus

    # 添加流行度惩罚/奖励：鼓励长尾物品
    final_scores += popularity_weight * normalized_popularity

    # 按综合得分重新排序
    sorted_indices = np.argsort(-final_scores)
    final_recommendations = [
        original_recommendations[i] for i in sorted_indices[:cutoff]
    ]

    return final_recommendations


print(f"\n为目标用户生成推荐...")
for user_id in tqdm(df_target_users["user_id"].values, desc="生成推荐"):
    try:
        # 使用后处理优化生成推荐
        recommended_items = post_process_recommendations(
            final_model,
            user_id,
            cutoff=20,
            extra_candidates=10,
            diversity_weight=0.3,
            popularity_weight=0.2,
        )

        item_list_str = " ".join(map(str, recommended_items))
        submission.append([user_id, item_list_str])
    except Exception as e:
        logger.warning(f"Error generating recommendations for user {user_id}: {e}")
        # 如果后处理失败，使用原始推荐
        try:
            recommended_items = final_model.recommend(user_id, cutoff=20)
            item_list_str = " ".join(map(str, recommended_items))
            submission.append([user_id, item_list_str])
        except:
            submission.append([user_id, ""])

submission_df = pd.DataFrame(submission, columns=["user_id", "item_list"])
submission_df.to_csv(submission_path, index=False)
logger.info(f"{submission_filename} generated successfully!")
print(f"\n✓ 提交文件生成成功: {submission_path}")

# ==========================
# 9. Final summary and validation
# ==========================
print("\n" + "=" * 60)
print("P3ALPHA增强版 - 优化完成")
print("=" * 60)

# 在验证集上快速评估最终模型
print("\n在验证集上快速评估最终模型...")
val_users_sample = (
    sampled_users if "sampled_users" in locals() else val_users_with_interactions[:1000]
)

total_recall = 0
valid_users = 0

for user in tqdm(val_users_sample[:500], desc="快速评估"):  # 只评估500个用户以节省时间
    if URM_val[user].nnz > 0:
        try:
            recommended_items = post_process_recommendations(
                final_model,
                user,
                cutoff=20,
                extra_candidates=10,
                diversity_weight=0.3,
                popularity_weight=0.2,
            )

            actual_items = URM_val[user].indices
            hits = len(set(recommended_items) & set(actual_items))
            recall = hits / len(actual_items) if len(actual_items) > 0 else 0
            total_recall += recall
            valid_users += 1
        except:
            continue

if valid_users > 0:
    final_recall_estimate = total_recall / valid_users
    print(f"📊 最终模型在验证集上的估计Recall@20: {final_recall_estimate:.6f}")

    # 与原始结果对比
    original_recall = 0.230940
    improvement = ((final_recall_estimate - original_recall) / original_recall) * 100
    print(f"📈 相对于原始结果(0.230940)的提升: {improvement:.2f}%")
else:
    final_recall_estimate = best_recall_20
    print(f"📊 使用贝叶斯搜索最佳Recall@20: {final_recall_estimate:.6f}")

print(f"\n⚙️  使用的参数:")
print(f"   - topK: {best_params.get('topK', 155)}")
print(f"   - alpha: {best_params.get('alpha', 0.9):.2f}")
print(f"   - normalize_similarity: {best_params.get('normalize_similarity', True)}")

print(f"\n🔧 应用的关键优化:")
print(f"   1. 用户活跃度降权 - 防止过度活跃用户主导")
print(f"   2. 物品流行度惩罚 - 提升长尾物品推荐")
print(f"   3. 分层抽样评估 - 更全面的评估策略")
print(f"   4. 精细参数搜索 - 在历史最佳附近搜索")
print(f"   5. 后处理优化 - 提升推荐多样性")

print(f"\n📁 提交文件: {submission_filename}")
print(f"📊 估计最终Recall@20: {final_recall_estimate:.6f}")
print("=" * 60)

# 保存优化总结
summary_file = os.path.join(output_dir, f"optimization_summary_{timestamp}.txt")
with open(summary_file, "w") as f:
    f.write("P3ALPHA优化总结\n")
    f.write("=" * 50 + "\n\n")
    f.write(f"原始Recall@20: 0.230940\n")
    f.write(f"优化后估计Recall@20: {final_recall_estimate:.6f}\n")
    f.write(f"提升: {((final_recall_estimate - 0.230940) / 0.230940 * 100):.2f}%\n\n")
    f.write(f"最佳参数:\n")
    f.write(f"  - topK: {best_params.get('topK', 155)}\n")
    f.write(f"  - alpha: {best_params.get('alpha', 0.9):.2f}\n")
    f.write(
        f"  - normalize_similarity: {best_params.get('normalize_similarity', True)}\n\n"
    )
    f.write("应用的关键优化:\n")
    f.write("  1. 用户活跃度降权\n")
    f.write("  2. 物品流行度惩罚\n")
    f.write("  3. 分层抽样评估\n")
    f.write("  4. 精细参数搜索\n")
    f.write("  5. 后处理优化\n")

print(f"\n📝 优化总结已保存到: {summary_file}")
