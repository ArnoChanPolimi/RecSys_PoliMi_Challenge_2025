# notebooks\analyze_interactions.py
import pandas as pd
import sys
import os
import logging
import numpy as np

# ==========================
# Set project root to Python path
# ==========================
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
sys.path.append(project_root)

# ==========================
# Logging configuration
# ==========================
log_dir = os.path.join(project_root, "log")
os.makedirs(log_dir, exist_ok=True)

logging.basicConfig(
    filename=os.path.join(log_dir, "Analysis.log"),
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Add spacing before new run
logger.info(
    "\n\n\n=============================== NEW RUN ===============================\n"
)

# ==========================
# 1. Load data
# ==========================
logger.info("===== 1. Loading data =====")
train_csv = os.path.join(project_root, "data", "data_train.csv")

USER_COL = "row"
ITEM_COL = "col"

try:
    df_train = pd.read_csv(train_csv)
    logger.info(f"Training data loaded successfully, shape={df_train.shape}")
except Exception as e:
    logger.exception(f"Failed to load training data: {e}")
    raise

logger.info(f"Total interactions: {len(df_train)}")
logger.info(f"Total users: {df_train[USER_COL].nunique()}")
logger.info(f"Total items: {df_train[ITEM_COL].nunique()}")

# ==========================
# 2. User interaction statistics
# ==========================
logger.info("===== 2. User interactions =====")
user_interactions = df_train.groupby(USER_COL).size()

user_most = user_interactions.idxmax()
user_most_cnt = user_interactions.max()
user_least = user_interactions.idxmin()
user_least_cnt = user_interactions.min()
avg_user = user_interactions.mean()
var_user = user_interactions.var()

logger.info("========== USER STATISTICS ==========")
logger.info(f"User with MOST interactions : {user_most} ({user_most_cnt} interactions)")
logger.info(
    f"User with LEAST interactions: {user_least} ({user_least_cnt} interactions)"
)
logger.info(f"Average interactions per user: {avg_user:.2f}")
logger.info(f"Variance of interactions per user: {var_user:.2f}")
logger.info("User interaction distribution (describe):")
logger.info(f"\n{user_interactions.describe()}")

# ==========================
# 3. Item interaction statistics
# ==========================
logger.info("===== 3. Item interactions =====")
item_interactions = df_train.groupby(ITEM_COL).size()

item_most = item_interactions.idxmax()
item_most_cnt = item_interactions.max()
item_least = item_interactions.idxmin()
item_least_cnt = item_interactions.min()
avg_item = item_interactions.mean()
var_item = item_interactions.var()

logger.info("========== ITEM STATISTICS ==========")
logger.info(f"Most viewed item : {item_most} ({item_most_cnt} views)")
logger.info(f"Least viewed item: {item_least} ({item_least_cnt} views)")
logger.info(f"Average views per item: {avg_item:.2f}")
logger.info(f"Variance of views per item: {var_item:.2f}")
logger.info("Item interaction distribution (describe):")
logger.info(f"\n{item_interactions.describe()}")

# ==========================
# 4. User frequency bins
# ==========================
logger.info("===== 4. User interaction bins =====")

# 自动确定合理区间（基于分位数）
bins = [0, 5, 10, 20, 50, 100, 200, 500, user_most_cnt]
labels = [f"{bins[i]+1}-{bins[i+1]}" for i in range(len(bins) - 1)]
user_bin_counts = (
    pd.cut(user_interactions, bins=bins, labels=labels, include_lowest=True)
    .value_counts()
    .sort_index()
)

logger.info("User interactions by frequency bin:")
for bin_label, count in user_bin_counts.items():
    logger.info(f"{bin_label} interactions: {count} users")
