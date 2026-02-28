import pandas as pd

# ⚠️ 改成你真实的 bayesian 输出目录
output_dir = "result_experiments/Bayesian_EASE"

df = pd.read_csv(f"{output_dir}/result_on_validation_df.csv")

print("COLUMNS:")
for c in df.columns:
    print(c)

print("\nBEST ROW (by validation metric):")
best_idx = df["RECALL"].idxmax()
print(df.loc[best_idx])
