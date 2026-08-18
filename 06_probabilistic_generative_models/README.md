# Probabilistic & Generative Models: Graphical Models, VAEs & Diffusion

This module covers variational lower bounds, Markov jump processes, and stochastic reverse-time diffusion models.

---

## 1. Variational Autoencoders & Evidence Lower Bound (ELBO)

For observed data $x$ and continuous latent variables $z \sim p(z) = \mathcal{N}(0, I)$, maximum marginal likelihood is lower-bounded via Jensen's Inequality:
$$\log p_\theta(x) \ge \mathbb{E}_{q_\phi(z|x)} \left[ \log p_\theta(x|z) \right] - D_{\text{KL}}\left( q_\phi(z|x) \,\|\, p(z) \right) \equiv \mathcal{L}_{\text{ELBO}}(\theta, \phi; x)$$
The **Reparameterization Trick** $z = \mu_\phi(x) + \sigma_\phi(x) \odot \epsilon$ where $\epsilon \sim \mathcal{N}(0, I)$ isolates stochasticity, allowing low-variance pathwise gradient backpropagation $\nabla_\phi \mathcal{L}_{\text{ELBO}}$.

---

## 2. Denoising Diffusion Probabilistic Models (DDPM)

### Forward Noising Chain
Progressively corrupts data $x_0$ with Gaussian noise over $T$ steps:
$$q(x_t | x_0) = \mathcal{N}\left( x_t; \sqrt{\bar{\alpha}_t} x_0, (1 - \bar{\alpha}_t) I \right), \quad \alpha_t = 1 - \beta_t, \quad \bar{\alpha}_t = \prod_{s=1}^t \alpha_s$$

### Reverse Generative Denoising Chain
Learns score function $\epsilon_\theta(x_t, t)$ to iteratively invert the Markov noise process:
$$x_{t-1} = \frac{1}{\sqrt{\alpha_t}} \left( x_t - \frac{1 - \alpha_t}{\sqrt{1 - \bar{\alpha}_t}} \epsilon_\theta(x_t, t) \right) + \sigma_t z, \quad z \sim \mathcal{N}(0, I)$$
