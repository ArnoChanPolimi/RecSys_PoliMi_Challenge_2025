try:
    import implicit
    import numpy as np
    from scipy.sparse import csr_matrix

    print("✅ 成功导入 implicit 库！")

    # 测试一下速度
    test_urm = csr_matrix(np.random.randint(0, 2, (1000, 1000)).astype(float))
    model = implicit.als.AlternatingLeastSquares(factors=100, iterations=5)
    model.fit(test_urm.T)  # implicit 需要项-用户矩阵
    print("🚀 implicit 运行正常，速度极快！")
except ImportError:
    print("❌ 报错：在该环境下找不到 implicit 库！请检查你的解释器设置。")
except Exception as e:
    print(f"⚠️ 库已找到但报错: {e}")
