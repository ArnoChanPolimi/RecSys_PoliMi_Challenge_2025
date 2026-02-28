# Recommenders\LinearHybridRecommender.py
import numpy as np
from Recommenders.BaseRecommender import BaseRecommender


class ScoresHybridRecommender(BaseRecommender):
    """
    逻辑：将多个推荐器的 scores 进行加权融合
    """

    def __init__(self, URM_train, recommender_1, recommender_2, recommender_3):
        super(ScoresHybridRecommender, self).__init__(URM_train)
        self.recommender_1 = recommender_1
        self.recommender_2 = recommender_2
        self.recommender_3 = recommender_3

    def fit(self, alpha=0.5, beta=0.3, gamma=0.2):
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

    def _compute_item_score(self, user_id_array, items_to_compute=None):
        # 1. 获取三个算法的原始分数
        res1 = self.recommender_1._compute_item_score(user_id_array, items_to_compute)
        res2 = self.recommender_2._compute_item_score(user_id_array, items_to_compute)
        res3 = self.recommender_3._compute_item_score(user_id_array, items_to_compute)

        # 2. 归一化 (Normalization) - 这一步是提升 Recall 的关键
        # 将每个用户的分值缩放到 [0, 1] 之间，防止某个算法分值过大霸屏
        res1 /= res1.max(axis=1, keepdims=True) + 1e-9
        res2 /= res2.max(axis=1, keepdims=True) + 1e-9
        res3 /= res3.max(axis=1, keepdims=True) + 1e-9

        # 3. 线性加权求和
        combined_scores = self.alpha * res1 + self.beta * res2 + self.gamma * res3

        return combined_scores
