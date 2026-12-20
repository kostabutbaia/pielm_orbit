# PIELM Orbit Determination

Physics-Informed Extreme Learning Machines (PIELM) applied to orbital determination. Given a small number of observed positions, the model reconstructs a full trajectory by enforcing Newton's law of gravitation as a closed-form physics constraint: no gradient-based training required. However, it does require careful selection of the hidden weights.

![](orbit_synthetic_iterations.gif)

## Quick Start

### Install dependencies

```bash
pip install torch numpy matplotlib
# For orbit_apophis only:
pip install astroquery plotly
```

### Run an experiment

```bash
python main.py orbit_synthetic   # Synthetic circular orbit : no internet needed
python main.py orbit_apophis     # Apophis asteroid via JPL Horizons : requires internet
python main.py helmholtz         # 1D Helmholtz PDE solved analytically + refined with Adam
python main.py spline_pinn       # 1D PINN with partial noisy observations
```

---

## Experiments

### `orbit_synthetic` : Synthetic Circular Orbit

Generates a synthetic circular orbit in 3D (radius 1.5 AU, angular velocity 0.017 rad/day). Uses only **5 observed positions** to reconstruct the full orbit via PIELM. The gravitational parameter μ = ω²a³ is assumed known. Plots the 5 observation points, the true orbit, and the PIELM prediction.

### `orbit_apophis` : Apophis Asteroid Orbit

Fetches the real trajectory of asteroid 99942 Apophis (2026 Jan–May) from JPL Horizons. Uses **5 initial positions** and enforces Newton's law of gravitation (μ_sun = 0.0002959 AU³/day²) to reconstruct the trajectory. Renders an interactive 3D Plotly figure with Earth's orbit for reference.

### `helmholtz` : 1D Helmholtz PDE

Solves the boundary value problem:

```
u''(x) + ω² sin(ωx) = 0,   x ∈ [0, 1],   u(0) = u(1) = 0
```

with ω = 6π (exact solution: u(x) = sin(ωx)). First solves analytically via the PIELM closed-form system, then refines with Adam.

### `spline_pinn` : 1D PINN with Noisy Data

Recovers u(x) = sin(πx) + 3x + 1 from 30 noisy observations while enforcing the Poisson PDE u'' + π²sin(πx) = 0. Uses a standard MLP trained with Adam, and compares against a polynomial baseline fit.

## Mathematical Background

### Extreme Learning Machine (ELM)

An ELM is a single-hidden-layer network where the hidden weights are **fixed at random initialization**. Only the output weights β are trained, using a closed-form least-squares solve : which is both fast and avoids local minima.

For a time input t, the network computes:

$$H(t) = \tanh(tW + B) \in \mathbb{R}^{N \times L}$$

$$R(t) = H(t)\,\beta \in \mathbb{R}^{N \times 3}$$

where W ∈ ℝ^{1×L} and B ∈ ℝ^{1×L} are fixed random, and β ∈ ℝ^{L×3} are the trained output weights.

---

### Time Normalization

We map physical time t ∈ [t_min, t_max] to normalized time τ ∈ [−1, 1]:

$$\tau = \frac{2(t - t_{\min})}{t_{\max} - t_{\min}} - 1, \qquad c = \frac{2}{t_{\max} - t_{\min}}$$

By the chain rule, derivatives in physical time scale as:

$$\frac{d^2 R}{dt^2} = c^2 \frac{d^2 R}{d\tau^2}$$

---

### Derivatives of H

Since $H = \tanh(\tau W + B)$, differentiation w.r.t. τ gives:

$$\dot{H} = \frac{dH}{d\tau} = W \cdot (1 - H^2)$$

$$\ddot{H} = \frac{d^2H}{d\tau^2} = -2W^2 \cdot H \cdot (1 - H^2)$$

The acceleration of the predicted orbit in physical time is therefore:

$$\ddot{R}(t) = c^2\,\ddot{H}(\tau)\,\beta$$

---

### Physics and Data Residuals

The gravitational ODE is $\ddot{r} = f(r)$, where $f(r) = -\mu\,r/|r|^3$.

**Physics residual** at collocation points $t_c$ (all N points):

$$R_p(\tau;\,\beta) = c^2\,\ddot{H}(\tau)\,\beta - f(R(\tau))$$

**Data residual** at observation times $t_d$ (first N_obs points):

$$R_d(\tau;\,\beta) = H(\tau_{\rm obs})\,\beta - R_{\rm obs}$$

---

### Closed-Form Optimal β

The combined loss is:

$$\mathcal{L} = \frac{1}{M}\|R_p\|_F^2 + \frac{1}{N}\|R_d\|_F^2$$

Setting ∇_β 𝓛 = 0 (derivations below) gives the **linear system**:

$$\boxed{\left[\frac{c^4}{M}\,\ddot{H}^T\ddot{H} + \frac{1}{N}\,H_{\rm obs}^T H_{\rm obs}\right]\beta = \frac{c^2}{M}\,\ddot{H}^T f + \frac{1}{N}\,H_{\rm obs}^T R_{\rm obs}}$$

Since $f(r) = -\mu r/|r|^3$ is nonlinear in β, we solve iteratively:

1. **Initialize**: approximate f ≈ −μ/R₀³ · H_c (linearize at a constant radius R₀)
2. **Iterate**: compute current prediction R = H β, update f with the actual radius |R|, re-solve for β (5 iterations suffices)

---

## Derivations

### Derivation 1 : Data Loss Gradient

#### 1. Start from the loss

$$L_d = \frac{1}{3N}\operatorname{Tr}(R_d^T R_d)$$

Since $R_d \in \mathbb{R}^{N \times 3}$, the trace sums squared entries : this is the normalized squared Frobenius norm:

$$L_d = \frac{1}{3N} \|R_d\|_F^2$$

#### 2. Substitute $R_d = H\beta - R_{\rm obs}$

$$L_d = \frac{1}{3N} \operatorname{Tr}\!\big((H\beta - R_{\rm obs})^T (H\beta - R_{\rm obs})\big)$$

#### 3. Expand

Using $(A-B)^T(A-B) = A^TA - A^TB - B^TA + B^TB$:

$$L_d = \frac{1}{3N} \operatorname{Tr}\!\Big(\beta^T H^T H \beta - \beta^T H^T R_{\rm obs} - R_{\rm obs}^T H \beta + R_{\rm obs}^T R_{\rm obs}\Big)$$

#### 4. Use trace properties

Since $\operatorname{Tr}(\beta^T H^T R_{\rm obs}) = \operatorname{Tr}(R_{\rm obs}^T H \beta)$, the two middle terms are equal:

$$L_d = \frac{1}{3N} \operatorname{Tr}\!\Big(\beta^T H^T H \beta - 2\beta^T H^T R_{\rm obs} + R_{\rm obs}^T R_{\rm obs}\Big)$$

#### 5. Differentiate term by term

**Term 1** : using $\nabla_\beta \operatorname{Tr}(\beta^T A \beta) = 2A\beta$ for symmetric $A = H^TH$:

$$\nabla_\beta \operatorname{Tr}(\beta^T H^T H \beta) = 2 H^T H \beta$$

**Term 2** : using $\nabla_\beta \operatorname{Tr}(\beta^T C) = C$:

$$\nabla_\beta(-2\operatorname{Tr}(\beta^T H^T R_{\rm obs})) = -2 H^T R_{\rm obs}$$

**Term 3** : no β dependence → 0.

#### 6. Combine

$$\nabla_\beta L_d = \frac{2}{3N}\Big(H^T H \beta - H^T R_{\rm obs}\Big) = \frac{2}{3N} H^T(H\beta - R_{\rm obs})$$

#### Final result

$$\boxed{\nabla_\beta L_d = \frac{2}{3N} H^T R_d}$$

**Dimension check:** $H^T R_d : (L\times N)(N\times 3) = L\times 3$ 

---

### Derivation 2 : Physics Loss Gradient

#### 1. Start from the loss

$$\mathcal{L}_p = \frac{1}{3N} \operatorname{Tr}(R_p^T R_p)$$

#### 2. Linearize f

When $f(r,t) = H_f\beta + F$ (linear in β), define:

$$H_p = c^2\ddot{H} - H_f, \qquad R_p = H_p\beta - F$$

#### 3. Substitute and expand

$$\mathcal{L}_p = \frac{1}{3N} \operatorname{Tr}\!\Big(\beta^T H_p^T H_p \beta - 2\beta^T H_p^T F + F^T F\Big)$$

#### 4. Differentiate

**Term 1:** $\nabla_\beta \operatorname{Tr}(\beta^T H_p^T H_p \beta) = 2H_p^T H_p \beta$

**Term 2:** $\nabla_\beta(-2\operatorname{Tr}(\beta^T H_p^T F)) = -2H_p^T F$

**Term 3:** 0 (no β dependence).

#### 5. Combine

$$\nabla_\beta \mathcal{L}_p = \frac{2}{3N}\Big(H_p^T H_p \beta - H_p^T F\Big) = \frac{2}{3N} H_p^T R_p$$

#### Final result (substituting $H_p = c^2\ddot{H} - H_f$)

$$\boxed{\nabla_\beta \mathcal{L}_p = \frac{2}{3N}(c^2\ddot{H} - H_f)^T R_p}$$

**Dimension check:** $H_p^T R_p : (L\times N)(N\times 3) = L\times 3$

---

### Setting ∇𝓛 = 0 : Full System

Setting $\nabla_\beta L_d + \nabla_\beta \mathcal{L}_p = 0$ and dividing through by the common factor:

$$\left[\frac{1}{M}(c^2\ddot{H} - H_f)^T(c^2\ddot{H} - H_f) + \frac{1}{N}H_{\rm obs}^T H_{\rm obs}\right]\beta = \frac{1}{M}(c^2\ddot{H} - H_f)^T F + \frac{1}{N}H_{\rm obs}^T R_{\rm obs}$$

**Special case : f depends on t only** (not on r): $H_f = 0$, so:

$$\left[\frac{c^4}{M}\ddot{H}^T\ddot{H} + \frac{1}{N}H_{\rm obs}^T H_{\rm obs}\right]\beta = \frac{c^2}{M}\ddot{H}^T f(t) + \frac{1}{N}H_{\rm obs}^T R_{\rm obs}$$

**Data only** (no physics): reduces to $H\beta = R_{\rm obs}$, solved by $\beta = H^\dagger R_{\rm obs}$.

---

### Gravity Linearization

For the nonlinear term $f(r) = -\mu\,r/|r|^3$, we linearize around a reference position $r_0$:

$$A_{\rm lin} = -\mu\!\left(\frac{I}{r_0^3} - \frac{3\,r_0 r_0^T}{r_0^5}\right), \qquad C_{\rm lin} = -\frac{3\mu}{r_0^3}\,r_0$$

$$f_l(r) = A_{\rm lin}\,r + C_{\rm lin}$$

In code, the iterative scheme uses the simpler approximation $f \approx -\mu\,H_c\,\beta / |R|^3$ evaluated at the current prediction, which converges in 5 iterations.

---

## References

1. **Near-Earth Asteroid orbit determination with Physics-Informed Extreme Learning Machine** 

2. **Neural ODE for astrodynamics**, John Martin : [preprint PDF](https://s3.amazonaws.com/amz.xcdsystem.com/A464D031-C624-C138-7D0E208E29BC4EDD_abstract_File25843/PreprintPaperUpload_867_0804072948.pdf)

3. **ML for orbit estimation** : [arXiv:2207.08993](https://arxiv.org/abs/2207.08993)
