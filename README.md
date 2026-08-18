# AI & ML Algorithmic Foundry: The Definitive Mathematical Monorepo

<p align="center">
  <img src="assets/badges/algorithmic_foundry_16.svg" width="31%" alt="Foundry Master" />
  <img src="assets/badges/first_principles_ai.svg" width="31%" alt="First Principles AI" />
  <img src="assets/badges/causal_inference_master.svg" width="31%" alt="Causal Discovery" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Architecture-16_Sub--Modules-blueviolet?style=for-the-badge&logo=codewars&logoColor=white" alt="Sub-Modules" />
  <img src="https://img.shields.io/badge/Tests-61%2F61_100%25_Passing-10b981?style=for-the-badge&logo=pytest&logoColor=white" alt="Tests" />
  <img src="https://img.shields.io/badge/Code_Style-Pure_NumPy_SciPy-fbbf24?style=for-the-badge&logo=numpy&logoColor=black" alt="Code Style" />
  <img src="https://img.shields.io/badge/Dependencies-Zero_Black_Box-38bdf8?style=for-the-badge&logo=python&logoColor=white" alt="Zero Dependencies" />
</p>

Welcome to the **AI & Machine Learning Algorithmic Foundry** (`ai-ml-algorithmic-foundry`) — an encyclopedia, production library, and interactive practice platform containing 16 modular sub-repositories that implement every foundational and advanced algorithm in Artificial Intelligence, Machine Learning, Deep Learning, Data Science, and Causal Inference from mathematical first principles in pure Python (vectorized NumPy and SciPy).

---

## Interactive Architectural Roadmap & Module Taxonomy

```mermaid
graph TD
    Root["AI & ML Algorithmic Foundry (16 Sub-Modules)"]
    
    Root --> P1["Core Machine Learning"]
    Root --> P2["Deep Learning & Architectures"]
    Root --> P3["Reinforcement & Probabilistic AI"]
    Root --> P4["Causal, Dynamical & Systems AI"]
    Root --> P5["Data Science, MLOps & Production"]
    
    P1 --> M1["01: Supervised Learning"]
    P1 --> M2["02: Unsupervised Learning"]
    P1 --> M8["08: Optimization & Search"]
    
    P2 --> M3["03: Deep Learning Foundations"]
    P2 --> M4["04: Transformers & LLMs"]
    P2 --> M7["07: Graph Neural Networks"]
    
    P3 --> M5["05: Reinforcement Learning"]
    P3 --> M6["06: Probabilistic & Generative Models"]
    P3 --> M12["12: Computational Neuroscience & SNNs"]
    
    P4 --> M9["09: Causal Inference & Discovery"]
    P4 --> M10["10: Time Series & Forecasting"]
    P4 --> M11["11: Federated & Privacy-Preserving ML"]
    
    P5 --> M13["13: Data Engineering & Feature Store"]
    P5 --> M14["14: Evaluation & Statistical Testing"]
    P5 --> M15["15: MLOps & System Design"]
    P5 --> M16["16: Industry Case Studies & Benchmarks"]
```

---

## Sub-Repository Catalog & Verification Status

| # | Module | Core Theoretical Framework | Implemented Algorithms | Tests | Notebook |
| :---: | :--- | :--- | :--- | :---: | :---: |
| **01** | **`01_supervised_learning`** | Convex loss manifolds, Subgradient optimality, Dual Quadratic Programming | OLS, Ridge, Coordinate Descent Lasso, SMO Support Vector Machines (RBF), Decision Trees, Random Forests, GBDT, Naive Bayes, KD-Tree k-NN | **5 / 5** | `.ipynb` |
| **02** | **`02_unsupervised_learning`** | Spectral graph theory, Information geometry, Expectation-Maximization | Principal Component Analysis (SVD), Kernel PCA, Exact Barnes-Hut t-SNE (Analytical KL Gradient), KMeans++, GMM (EM Algorithm), DBSCAN, Spectral Clustering | **4 / 4** | `.ipynb` |
| **03** | **`03_deep_learning_foundations`** | Dynamic DAG Adjoint Sensitivities, GEMM Lowerings, Adaptive Moment Estimators | Dynamic Reverse-Mode Autograd Tensor Engine, `im2col`/`col2im` 2D Convolution, MaxPool2D, BatchNorm, LayerNorm, AdamW, Nesterov SGD, RMSprop, Lion, LSTM, GRU | **5 / 5** | `.ipynb` |
| **04** | **`04_transformers_and_llms`** | Complex-Plane Unitary Embeddings, KV-Caching, Pre-LayerNorm Gated Units | Scaled Dot-Product, Multi-Head Attention, Rotary Position Embeddings (RoPE), KV-Caching Buffer, Causal GPT Transformer with RMSNorm & SwiGLU, Seq2Seq Encoder-Decoder | **4 / 4** | `.ipynb` |
| **05** | **`05_reinforcement_learning`** | Bellman Contraction Mappings, Policy Gradient Theorem, GAE | Value Iteration, Policy Iteration, Tabular Q-Learning, SARSA, Deep Q-Network (DQN) with Replay Buffer & Target Sync, REINFORCE, Actor-Critic A2C, PPO with GAE | **4 / 4** | `.ipynb` |
| **06** | **`06_probabilistic_generative_models`** | Variational Lower Bounds (ELBO), Markov Jump Processes, Reverse Langevin Chains | Hidden Markov Models (Viterbi, Forward-Backward, Baum-Welch EM), Variational Autoencoders (Reparameterization Trick), Denoising Diffusion Probabilistic Models (DDPM) | **3 / 3** | `.ipynb` |
| **07** | **`07_graph_neural_networks`** | Normalized Graph Laplacians, Spatial Attention, Inductive Node Aggregation | Spectral Graph Convolution (GCN), Graph Attention (GAT) with LeakyReLU Attention, GraphSAGE Mean Neighborhood Aggregator | **3 / 3** | `.ipynb` |
| **08** | **`08_optimization_and_search`** | Quasi-Newton Hessian Inverses, Swarm Metaheuristics, Tree Search Policies | Conjugate Gradient (Polak-Ribière), L-BFGS Two-Loop Recursion, Nelder-Mead Simplex, Genetic Algorithm, Particle Swarm Optimization (PSO), Monte Carlo Tree Search (MCTS / UCT) | **4 / 4** | `.ipynb` |
| **09** | **`09_causal_inference_and_discovery`** | Pearl's do-Calculus, d-Separation, Neyman Orthogonality | Non-linear Structural Equation Models (SEMs), Backdoor/Frontdoor Adjustment, PC Algorithm with Fisher's Z conditional independence tests, Inverse Probability Weighting (IPW), Doubly Robust Estimator | **4 / 4** | `.ipynb` |
| **10** | **`10_time_series_and_forecasting`** | Wold Decomposition, State-Space Estimators, Neural Basis Function Expansions | Fractional Differencing ($d \in \mathbb{R}$), ARIMA/SARIMA, Holt-Winters Exponential Smoothing, Linear Kalman Filter, Sequential Monte Carlo Particle Filter (SIR), Doubly Residual N-BEATS | **4 / 4** | `.ipynb` |
| **11** | **`11_federated_and_privacy_preserving_ml`** | $(\epsilon, \delta)$-Differential Privacy, Distributed Optimization, Finite Field MPC | Laplace Mechanism, Gaussian Mechanism, DP-SGD with per-sample gradient clipping, Federated Server, FedAvg, FedProx with proximal regularization, Shamir Secret Sharing (k-of-n), Zero-Sum Secure Aggregation | **3 / 3** | `.ipynb` |
| **12** | **`12_computational_neuroscience_and_spiking_neural_networks`** | Biophysical Conductances, Hebbian Plasticity, Surrogate Gradient Descent | Hodgkin-Huxley 4D model, Izhikevich 2D quadratic model, Leaky Integrate-and-Fire (LIF), Spike-Timing-Dependent Plasticity (STDP), BCM rule, Spiking Neural Network with Surrogate Gradient BPTT | **3 / 3** | `.ipynb` |
| **13** | **`13_data_engineering_and_feature_store`** | Sublinear Streaming Sketches, Cross-Validated Bayesian Encodings, Iterative Imputation | Count-Min Sketch, HyperLogLog (HLL) Cardinality Estimator, Reservoir Sampling, Out-of-Fold Target Encoding, Weight of Evidence (WoE), MICE Multivariate Imputer, Isolation Forest, Local Outlier Factor (LOF) | **5 / 5** | `.ipynb` |
| **14** | **`14_evaluation_and_statistical_testing`** | Multiple Hypothesis Control, Proper Scoring Rules, Serial Purging | Non-Parametric Permutation Tests, 2-Sample Kolmogorov-Smirnov Test, Benjamini-Hochberg False Discovery Rate (FDR), Exact ROC-AUC & PR-AUC, Expected Calibration Error (ECE), Purged & Embargoed Cross-Validation, Stationary Block Bootstrap | **3 / 3** | `.ipynb` |
| **15** | **`15_mlops_and_system_design`** | Statistical Shift Quantiles, Quantization Noise Bounds, Model Distillation | Population Stability Index (PSI), Wasserstein-1 Drift Distance, Sequential CUSUM Change-Point Detector, Uniform Int8 Post-Training Quantization (PTQ), Magnitude Weight Pruning, Knowledge Distillation Loss | **3 / 3** | `.ipynb` |
| **16** | **`16_data_science_case_studies_and_benchmarks`** | Market Microstructure Dynamics, Dual-Encoder Embeddings, Semi-Parametric Survival | Level-2 Limit Order Book (LOB) Imbalance, Volume-Synchronized Probability of Toxicity (VPIN), Implicit ALS Matrix Factorization, Two-Tower Vector Candidate Retrieval, Cox Proportional Hazards Model | **3 / 3** | `.ipynb` |

---

## Interactive Practice Arena CLI

Use the built-in CLI to practice algorithms, inspect mathematical formulations, and execute performance benchmarks:

```bash
# View interactive curriculum catalog
python practice_arena.py list

# Run performance and memory benchmarks
python practice_arena.py benchmark

# Run the complete test suite across all 16 modules
python practice_arena.py test
```
