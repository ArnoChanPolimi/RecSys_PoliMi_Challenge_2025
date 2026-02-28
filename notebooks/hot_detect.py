import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import sys

# ==================== 项目路径配置 ====================
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.insert(0, project_root)

# ==========================
# 配置路径
# ==========================
# 修改为绝对路径引用
DATA_TRAIN_PATH = os.path.join(project_root, "data", "data_train.csv")
# 这里的提交文件名请确保路径正确
# SUBMISSION_PATH = os.path.join(
#     project_root, "data", "output_data", "submission_Fixed_0106_2308.csv"
# )
SUBMISSION_PATH = os.path.join(
    project_root, "data", "output_data", "submission_Fixed_0107_2342.csv"
)
# SUBMISSION_PATH = os.path.join(
#     project_root, "log", "Search_5_fixedPara", "submission_Search_5_0106_2218.csv"
# )


print(f"检测项目根目录: {project_root}")
print(f"正在加载训练数据: {DATA_TRAIN_PATH}")

# 1. 加载训练数据并计算全局热门度
df_train = pd.read_csv(DATA_TRAIN_PATH)
item_popularity = df_train.groupby("col").size().sort_values(ascending=False)
total_items = df_train["col"].max() + 1

# 获取 Top 100 热门物品的 ID
top_100_popular = item_popularity.head(100).index.tolist()
top_500_popular = item_popularity.head(500).index.tolist()

print(f"数据集共有物品: {total_items}")
print(f"训练集中平均每个物品被互动次数: {item_popularity.mean():.2f}")

# 2. 加载提交文件
df_sub = pd.read_csv(SUBMISSION_PATH)


def analyze_pop(item_list_str):
    items = [int(i) for i in item_list_str.split()]
    # 计算这 20 个推荐里，有多少是在全局 Top 100/500 里的
    in_top_100 = len(set(items) & set(top_100_popular))
    in_top_500 = len(set(items) & set(top_500_popular))
    # 计算这些物品在训练集中的平均热度排位
    pop_ranks = [
        item_popularity.index.get_loc(i) if i in item_popularity.index else total_items
        for i in items
    ]
    return in_top_100, in_top_500, np.mean(pop_ranks)


# 应用分析
results = df_sub["item_list"].apply(analyze_pop)
df_sub[["top100_count", "top500_count", "avg_rank"]] = pd.DataFrame(
    results.tolist(), index=df_sub.index
)

# ==========================
# 3. 打印分析报告
# ==========================
print("\n" + "=" * 30)
print(f"分析文件: {os.path.basename(SUBMISSION_PATH)}")
print("=" * 30)
print(f"每个用户推荐的 20 个物品中：")
print(f" - 平均有 {df_sub['top100_count'].mean():.2f} 个属于全站 Top 100 热门")
print(f" - 平均有 {df_sub['top500_count'].mean():.2f} 个属于全站 Top 500 热门")
print(f" - 推荐物品的平均热度排名: {df_sub['avg_rank'].mean():.0f} (越小越热门)")

# 可视化分布
plt.figure(figsize=(10, 5))
plt.hist(df_sub["avg_rank"], bins=50, color="skyblue", edgecolor="black")
plt.title("Distribution of Recommended Items Popularity Rank")
plt.xlabel("Popularity Rank (0 = Most Popular)")
plt.ylabel("Number of Users")
plt.axvline(
    df_sub["avg_rank"].mean(),
    color="red",
    linestyle="dashed",
    label=f"Mean Rank: {df_sub['avg_rank'].mean():.0f}",
)
plt.legend()
plt.show()
