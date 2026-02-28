# 🎬 Movie Recommendation Challenge - PoliMi (2025)

<table border="0">
  <tr>
    <td width="70%">
      <h2>👤 Student Information</h2>
      <ul>
        <li><b>Student:</b> Hong </li>
        <li><b>Program:</b> Master's in Telecommunication Engineering</li>
        <li><b>Institution:</b> Politecnico di Milano</li>
        <li><b>Period:</b> Oct. 2025 – Jan. 2026</li>
      </ul>
    </td>
    <td width="30%" align="center">
      <img src="images/POLIMI_LOGO.svg" alt="Politecnico di Milano Logo" width="200">
    </td>
  </tr>
</table>

---

## 🔗 Project Context & Attribution
- **Kaggle:** [Recommender System 2025 Challenge - Polimi](https://www.kaggle.com/competitions/recommender-system-2025-challenge-polimi)
- **Goal:** Recommend 20 relevant items for each user.
- **Base Framework:** [RecSys_Course_AT_PoliMi](https://github.com/recsyspolimi/RecSys_Course_AT_PoliMi) by Prof. Maurizio Ferrari Dacrema.

---

##  Key Project Focus: Signal Recovery under Extreme Sparsity
The dataset contains **3.8M interactions**, but with 27k users and 7k items, the **User-Rating Matrix (URM)** density is extremely low. My project focuses on:
1. **Computational Scalability:** How to compute similarities for millions of rows without memory exhaustion.
2. **Bias Mitigation:** Balancing the "Popularity Bias" to uncover the long-tail interests of users.

---

##  Hardcore Engineering & Algorithmic Logic

### 1. High-Performance Sparse Matrix & Cython
Standard Python loops for 3.8M interactions are impossible.
- **Memory Management:** Leveraged `scipy.sparse` **CSR/CSC** formats. Choosing CSR for user-based slicing and CSC for item-based calculations to ensure $O(1)$ access speed where it matters.
- **Performance:** Rewrote the core similarity kernels in **Cython**. By utilizing `Parallel` and bypassing the Python GIL, I reduced the training time for SLIM-ElasticNet from hours to minutes, allowing for more iterations in hyperparameter tuning.



### 2. Why these Algorithms? (Matching Models to Data)
| Algorithm | Feature Addressed | Why it works here? |
| :--- | :--- | :--- |
| **SLIM ElasticNet** | Sparse Dependencies | Learns the similarity matrix directly via regression. L1 regularization acts as a feature selector, removing noise in sparse item relations. |
| **RP3beta** | Long-tail discovery | A graph-based random walk. By adjusting the $\beta$ parameter, I suppressed overly popular items (hubs) and boosted the signal of niche movies. |
| **PureSVD** | Global Structure | Captures latent factors that neighbor-based KNNs miss due to missing links in the interaction graph. |



### 3. Hybridization & Ensemble Strategy
Top-tier RecSys performance comes from ensemble methods. I implemented a **Linear Weighted Hybrid**:
$$Score_{final} = w_1 \cdot \text{norm}(S_{SLIM}) + w_2 \cdot \text{norm}(S_{RP3\beta}) + w_3 \cdot \text{norm}(S_{SVD})$$
- **Rational:** SLIM handles the core signal, RP3beta adds variety and novelty, while SVD provides global stability. 
- **Tuning:** Weights were optimized using a 20% holdout validation set with **Bayesian Optimization** (50+ iterations).

### 4. Bayesian Hyperparameter Tuning (扫参)
Used `BayesianSkoptSearch` to explore the non-linear relationship between:
- `topK`: Controls the locality of the model.
- `shrinkage`: Prevents high similarity scores between items with very few common interactions.
- `alpha`/`beta`: Controls the random walk's degree of popularity suppression.

---

## 📂 Repository Structure
- `Recommenders/`: Personalized implementations and Hybrid logic.
- `Base/`: Recommender interfaces and evaluation metrics.
- `run_compile_all_cython.py`: The gateway to high-performance computing.