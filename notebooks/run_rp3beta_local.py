import os
import sys
import pandas as pd
import numpy as np
# --- 修复 Numpy 2.0 兼容性补丁 ---
if not hasattr(np, 'in1d'):
    np.in1d = np.isin
import scipy.sparse as sps
from datetime import datetime

# 1. 路径修复
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.insert(0, project_root)

# 2. 精准对齐函数名 (依据你提供的代码内容)
try:
    from Recommenders.GraphBased.RP3betaRecommender import RP3betaRecommender
    from Evaluation.Evaluator import EvaluatorHoldout
    # 重点：文件名和函数名不一致，这里必须这么写
    from Data_manager.split_functions.split_train_validation_random_holdout import split_train_in_two_percentage_global_sample as split_train_validation
    
    print("✅ [LOG] 函数名已对齐，模块加载成功！")
except ImportError as e:
    print(f"❌ [ERROR] 导入失败: {e}")
    sys.exit(1)

# ---------------------------------------------------------
# 3. 运行逻辑
# ---------------------------------------------------------
DATA_DIR = os.path.join(project_root, 'data')
OUTPUT_DIR = os.path.join(DATA_DIR, 'output_data')
LOG_FILE = os.path.join(OUTPUT_DIR, 'rp3beta_tuning_log.txt')

if not os.path.exists(OUTPUT_DIR): os.makedirs(OUTPUT_DIR)

print(f"📡 [LOG] 正在加载数据...")
raw_data = pd.read_csv(os.path.join(DATA_DIR, 'data_train.csv'))
print(f"📡 [LOG] 正在加载数据 (隐式反馈格式: row col)...")
raw_data = pd.read_csv(os.path.join(DATA_DIR, 'data_train.csv'))

# 核心修正：既然没有 data 列，我们手动创建一个全为 1 的数组
rows = raw_data['row'].values
cols = raw_data['col'].values
values = np.ones(len(rows)) # 每一行代表一次点击/购买，权重设为 1

URM_all = sps.coo_matrix((values, (rows, cols))).tocsr()

print(f"✅ [SUCCESS] URM 构建完成! 形状: {URM_all.shape}, 交互数: {URM_all.nnz}")# 使用 80% 训练，20% 验证 (这里的参数名是 train_percentage=0.8)

URM_train, URM_test = split_train_validation(URM_all, train_percentage=0.8)
evaluator = EvaluatorHoldout(URM_test, cutoff_list=[10])

# 调参
alphas = [0.6]
betas = [0.2, 0.3, 0.4, 0.5]
topKs = [100]

print(f"🔎 [LOG] 开始网格搜索，结果将同步存入: {LOG_FILE}")
with open(LOG_FILE, 'a') as f:
    f.write(f"\n--- New Session: {datetime.now()} ---\n")
    for k in topKs:
        for a in alphas:
            for b in betas:
                model = RP3betaRecommender(URM_train)
                model.fit(topK=k, alpha=a, beta=b, implicit=True)
                results_df, _ = evaluator.evaluateRecommender(model)
                current_map = results_df.loc[10]["MAP"]
                
                res = f"topK={k}, alpha={a}, beta={b} | MAP@10: {current_map:.5f}"
                print(res)
                f.write(res + "\n")

print(f"\n✅ [SUCCESS] 任务终于跑通了！结果在 {LOG_FILE}")