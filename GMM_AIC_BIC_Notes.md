# Gaussian Mixture Models, AIC and BIC — Clear Notes

These notes explain Gaussian mixture models (GMMs) and the two scores used to choose how many Gaussians to use: **AIC** and **BIC**. Every formula is built step by step, every symbol is defined before it is used, and every idea has a small worked example with full arithmetic.

The running example throughout is the UMAP → GMM pipeline:

> 40 Steinhardt order parameters per Cr atom → standardise → UMAP (40D → 3D) → **GMM on the 3D points** → phase label + confidence per atom

---

## Contents

1. [Notation used in these notes](#1-notation-used-in-these-notes)
2. [The problem a GMM solves](#2-the-problem-a-gmm-solves)
3. [One blob = one Gaussian](#3-one-blob--one-gaussian)
4. [Mixing blobs: the GMM formula](#4-mixing-blobs-the-gmm-formula)
5. [Responsibility: which blob does an atom belong to?](#5-responsibility-which-blob-does-an-atom-belong-to)
6. [Log-likelihood: measuring how well the model fits](#6-log-likelihood-measuring-how-well-the-model-fits)
7. [The EM algorithm: how the Gaussians are found](#7-the-em-algorithm-how-the-gaussians-are-found)
8. [Choosing K: why we need AIC and BIC](#8-choosing-k-why-we-need-aic-and-bic)
9. [Counting parameters, p](#9-counting-parameters-p)
10. [AIC](#10-aic--akaike-information-criterion)
11. [BIC](#11-bic--bayesian-information-criterion)
12. [AIC vs BIC side by side](#12-aic-vs-bic-side-by-side)
13. [Optional: where the AIC and BIC penalties come from](#13-optional-where-the-aic-and-bic-penalties-come-from)
14. [Practical recipe and scikit-learn](#14-practical-recipe-and-scikit-learn)
15. [Formula cheat sheet](#15-formula-cheat-sheet)
16. [Practice problems](#16-practice-problems)

---

## 1. Notation used in these notes

| Symbol | Meaning |
|---|---|
| $N$ | number of atoms (data points) |
| $i$ | index of an atom, $i = 1, \dots, N$ |
| $d$ | number of dimensions of each point (here $d = 3$, the UMAP coordinates) |
| $\mathbf{y}_i$ | position of atom $i$ in UMAP space, $\mathbf{y}_i = (u_{i1}, u_{i2}, u_{i3})$ |
| $K$ | number of Gaussians (components) in the mixture |
| $k$ | index of a Gaussian, $k = 1, \dots, K$ |
| $\boldsymbol\mu_k$ | centre (mean vector) of Gaussian $k$ |
| $\boldsymbol\Sigma_k$ | covariance matrix of Gaussian $k$: its size, stretch and tilt |
| $\pi_k$ | weight of Gaussian $k$: fraction of atoms expected in it |
| $\gamma_{ik}$ | responsibility: probability that atom $i$ belongs to Gaussian $k$ |
| $\ln$ | natural logarithm (base $e$) |
| $L$ | likelihood of the data under the model |
| $\hat{L}$ | the *maximum* likelihood, reached after fitting |
| $p$ | number of free parameters in the model |

> **Two different Σ's.** The bold $\boldsymbol\Sigma_k$ is a covariance matrix. The large $\sum$ is "add up". They look similar but mean completely different things. In these notes the summation sign always has limits written on it, like $\sum_{i=1}^{N}$.

---

## 2. The problem a GMM solves

After UMAP, every Cr atom is a point in 3D. Atoms with similar local environments land close together, so the plot shows a few dense **blobs**. Each blob is a candidate phase (sheet, chain, drop, …).

We want to answer:

1. **How many** blobs are there?
2. **Where** is each blob, and what shape is it?
3. **Which** blob does each atom belong to, and **how sure** are we?

Drawing spheres by hand fails because real blobs are stretched and tilted, edge atoms get forced into yes/no answers, and the choice is subjective. A GMM fixes all three: each blob gets a fitted **tilted ellipsoid**, each atom gets a **probability** for each blob, and the number of blobs is chosen by a **score** (AIC or BIC).

---

## 3. One blob = one Gaussian

### 3.1 Start in 1D

For a single variable $x$, the Gaussian (normal) distribution is

$$
\mathcal{N}(x \mid \mu, \sigma^2) = \frac{1}{\sqrt{2\pi\sigma^2}}\,\exp\!\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)
$$

| Piece | Meaning |
|---|---|
| $\mu$ | mean: where the peak is |
| $\sigma^2$ | variance: how wide the bell is ($\sigma$ = standard deviation) |
| $\dfrac{(x-\mu)^2}{\sigma^2}$ | squared distance from the mean, measured in units of $\sigma$ |
| $\exp(\dots)$ | gives the bell shape: 1 at the centre, falling smoothly away |
| $\dfrac{1}{\sqrt{2\pi\sigma^2}}$ | normalisation: makes the total area under the curve equal to 1 |

The vertical bar "∣" is read as "given": $\mathcal{N}(x \mid \mu, \sigma^2)$ is "the density at $x$, given mean $\mu$ and variance $\sigma^2$".

### 3.2 The same thing in $d$ dimensions

$$
\boxed{\;\mathcal{N}(\mathbf{y} \mid \boldsymbol\mu, \boldsymbol\Sigma) = \frac{1}{(2\pi)^{d/2}\sqrt{\det\boldsymbol\Sigma}}\,\exp\!\left(-\tfrac12\, d_M^2\right)\;}
$$

with the **squared Mahalanobis distance**

$$
d_M^2 = (\mathbf{y}-\boldsymbol\mu)^{\mathsf T}\,\boldsymbol\Sigma^{-1}\,(\mathbf{y}-\boldsymbol\mu)
$$

| Piece | Meaning |
|---|---|
| $\mathbf{y}$ | the point where we evaluate the density |
| $\boldsymbol\mu$ | centre of the blob ($d$ numbers) |
| $\boldsymbol\Sigma$ | $d \times d$ covariance matrix; diagonal = spread along each axis, off-diagonal = tilt |
| $\boldsymbol\Sigma^{-1}$ | matrix inverse of $\boldsymbol\Sigma$ |
| $\det\boldsymbol\Sigma$ | determinant of $\boldsymbol\Sigma$: measures the blob's "volume" |
| $^{\mathsf T}$ | transpose: turns a column vector into a row vector |
| $d_M$ | distance from the centre **in units of the blob's own spread in that direction** |

**1D vs $d$-dimensional, side by side:**

| 1D | $d$ dimensions |
|---|---|
| $\mu$ | $\boldsymbol\mu$ |
| $\sigma^2$ | $\boldsymbol\Sigma$ |
| $1/\sigma^2$ | $\boldsymbol\Sigma^{-1}$ |
| $(x-\mu)^2/\sigma^2$ | $(\mathbf{y}-\boldsymbol\mu)^{\mathsf T}\boldsymbol\Sigma^{-1}(\mathbf{y}-\boldsymbol\mu)$ |
| $\sqrt{2\pi\sigma^2}$ | $(2\pi)^{d/2}\sqrt{\det\boldsymbol\Sigma}$ |

For $d = 3$: $(2\pi)^{3/2} = 15.750$.

**Shape:** contours of constant density are surfaces of constant $d_M$. In 3D these are **ellipsoids**. If $\boldsymbol\Sigma = \sigma^2 I$ (same spread everywhere, no tilt; $I$ = identity matrix), they become spheres. So a sphere is a special case of a Gaussian.

### 3.3 Worked example: shape matters, not just distance

Blob centre $\boldsymbol\mu = (0,0,0)$ and

$$
\boldsymbol\Sigma = \begin{pmatrix} 2 & 1 & 0 \\ 1 & 2 & 0 \\ 0 & 0 & 1 \end{pmatrix}
$$

This blob is tilted along the diagonal in the $u_1$–$u_2$ plane. Along $u_3$ it is independent of the others, with variance 1.

- **Determinant:** $(2\cdot2 - 1\cdot1)\times 1 = 3$
- **Inverse** (each block inverted separately):
  $$\boldsymbol\Sigma^{-1} = \begin{pmatrix} 2/3 & -1/3 & 0 \\ -1/3 & 2/3 & 0 \\ 0 & 0 & 1 \end{pmatrix}$$
- **Prefactor:** $\dfrac{1}{15.750 \times \sqrt{3}} = \dfrac{1}{27.279} = 0.03666$

| Atom | Ordinary distance | $\boldsymbol\Sigma^{-1}\mathbf{y}$ | $d_M^2$ | Density $= 0.03666\, e^{-d_M^2/2}$ |
|---|---|---|---|---|
| A (1, 1, 0) | 1.414 | (1/3, 1/3, 0) | 2/3 = 0.667 | 0.03666 × 0.7165 = **0.0263** |
| C (0, 0, 1) | 1.000 | (0, 0, 1) | 1 | 0.03666 × 0.6065 = **0.0222** |
| B (1, −1, 0) | 1.414 | (1, −1, 0) | 2 | 0.03666 × 0.3679 = **0.0135** |

($d_M^2$ is $\mathbf{y}$ dotted with $\boldsymbol\Sigma^{-1}\mathbf{y}$. For A: $1\cdot\tfrac13 + 1\cdot\tfrac13 + 0 = \tfrac23$.)

**Lesson:** A is *farther* from the centre than C but *more* typical of the blob, because it lies along the direction the blob is stretched. A and B are equally far away, yet A is twice as dense.

---

## 4. Mixing blobs: the GMM formula

### 4.1 The generative story

Imagine nature making your UMAP plot one atom at a time:

1. Pick a blob $k$ at random, with probability $\pi_k$.
2. Place the atom at a random position drawn from that blob's Gaussian $\mathcal{N}(\boldsymbol\mu_k, \boldsymbol\Sigma_k)$.

### 4.2 The GMM density

The total density at any point $\mathbf{y}$ is the weighted sum of all the blobs:

$$
\boxed{\;p(\mathbf{y}) = \sum_{k=1}^{K} \pi_k\, \mathcal{N}(\mathbf{y} \mid \boldsymbol\mu_k, \boldsymbol\Sigma_k)\;}
$$

with the weights obeying

$$
\pi_k \ge 0, \qquad \sum_{k=1}^{K} \pi_k = 1
$$

**Analogy: lamps in a dark room.** Each Gaussian is a lamp. $\boldsymbol\mu_k$ is where it stands, $\boldsymbol\Sigma_k$ is the shape of its beam, and $\pi_k$ is its power. $p(\mathbf{y})$ is the total brightness at point $\mathbf{y}$.

The full set of unknowns is

$$
\theta = \{\pi_1, \dots, \pi_K,\ \boldsymbol\mu_1, \dots, \boldsymbol\mu_K,\ \boldsymbol\Sigma_1, \dots, \boldsymbol\Sigma_K\}
$$

where $\theta$ (theta) is shorthand for "all the model's parameters".

---

## 5. Responsibility: which blob does an atom belong to?

### 5.1 Formula

Using Bayes' rule, the probability that atom $i$ came from Gaussian $k$ is

$$
\boxed{\;\gamma_{ik} = \frac{\pi_k\,\mathcal{N}(\mathbf{y}_i \mid \boldsymbol\mu_k, \boldsymbol\Sigma_k)}{\displaystyle\sum_{j=1}^{K} \pi_j\,\mathcal{N}(\mathbf{y}_i \mid \boldsymbol\mu_j, \boldsymbol\Sigma_j)}\;}
$$

- **Numerator:** the light from lamp $k$ at atom $i$.
- **Denominator:** the total light from all lamps at atom $i$. It equals $p(\mathbf{y}_i)$.
- For each atom, the responsibilities add up to 1: $\sum_{k=1}^{K}\gamma_{ik} = 1$.

From responsibilities you get:

- **Hard label:** the $k$ with the largest $\gamma_{ik}$, written $\arg\max_k \gamma_{ik}$ ("the $k$ that makes $\gamma_{ik}$ biggest").
- **Confidence:** $\max_k \gamma_{ik}$. Values below about 0.9 flag uncertain atoms, typically at sheet edges, chain ends and junctions.

**What γ means, precisely:** it is the probability of belonging to blob $k$ *given the fitted model*. It does not mean the atom is physically "75% sheet". But a low confidence usually has a physical cause: the atom's environment really is intermediate.

### 5.2 Worked example in 3D

| | Blob A | Blob B |
|---|---|---|
| $\pi$ | 0.6 | 0.4 |
| $\boldsymbol\mu$ | (0, 0, 0) | (3, 0, 0) |
| $\boldsymbol\Sigma$ | diag(1, 1, 1) | diag(4, 1, 1) |
| $\det\boldsymbol\Sigma$ | 1 | 4 |

"diag(a, b, c)" means a diagonal matrix with $a, b, c$ on the diagonal and zeros elsewhere. Atom at $\mathbf{y} = (1, 0, 0)$:

**Blob A**
- $d_M^2 = \dfrac{(1-0)^2}{1} = 1$
- $\mathcal{N}_A = \dfrac{1}{15.750 \times 1}\, e^{-0.5} = 0.06349 \times 0.6065 = 0.03851$

**Blob B**
- $d_M^2 = \dfrac{(1-3)^2}{4} = 1$
- $\mathcal{N}_B = \dfrac{1}{15.750 \times 2}\, e^{-0.5} = 0.03175 \times 0.6065 = 0.01926$

**Responsibilities**
- $\pi_A \mathcal{N}_A = 0.6 \times 0.03851 = 0.02311$
- $\pi_B \mathcal{N}_B = 0.4 \times 0.01926 = 0.00770$
- Sum = 0.03081
- $\gamma_A = 0.02311 / 0.03081 = \mathbf{0.75}$, $\quad \gamma_B = \mathbf{0.25}$

Both blobs are at the same Mahalanobis distance (1), but A wins 3 : 1 because it is more compact (2× denser) and has more atoms (1.5× the weight): $2 \times 1.5 = 3$.

---

## 6. Log-likelihood: measuring how well the model fits

### 6.1 Likelihood

The **likelihood** is the probability density of seeing *all* the atoms where they actually are, given the parameters $\theta$. Atoms are treated as independent, so we multiply:

$$
L(\theta) = \prod_{i=1}^{N} p(\mathbf{y}_i)
$$

where $\prod$ means "multiply together". A good model puts high density where the atoms are, so $L$ is large.

### 6.2 Why we use the log

Each $p(\mathbf{y}_i)$ is a small number. Multiplying 13,408 numbers of about 0.03 gives $0.03^{13408} \approx 10^{-20419}$, far too small for a computer to store. Taking the natural log turns the product into a sum of manageable numbers:

$$
\boxed{\;\ln L(\theta) = \sum_{i=1}^{N} \ln p(\mathbf{y}_i) = \sum_{i=1}^{N} \ln\!\left(\sum_{k=1}^{K}\pi_k\,\mathcal{N}(\mathbf{y}_i \mid \boldsymbol\mu_k, \boldsymbol\Sigma_k)\right)\;}
$$

- $\ln L$ is usually a large negative number.
- **Higher (less negative) = better fit.**
- Fitting a GMM means finding the $\theta$ that makes $\ln L$ as large as possible. That maximum value is written $\ln\hat{L}$.

### 6.3 Worked example (1D, five atoms)

Atoms at $\{1, 2, 5, 8, 9\}$, $K = 2$, $\pi_1 = \pi_2 = 0.5$, so $p(x) = 0.5\,\mathcal{N}_1(x) + 0.5\,\mathcal{N}_2(x)$.

| | Model 1: $\mu = 1, 9$; $\sigma^2 = 4$ | Model 2: $\mu = 2.207, 7.793$; $\sigma^2 = 2.199$ |
|---|---|---|
| Prefactor $1/\sqrt{2\pi\sigma^2}$ | 0.1995 | 0.2690 |
| $\ln p$ at $x = 1$ | −2.305 | −2.337 |
| $\ln p$ at $x = 2$ | −2.428 | −2.015 |
| $\ln p$ at $x = 5$ | −3.612 | −3.087 |
| $\ln p$ at $x = 8$ | −2.428 | −2.015 |
| $\ln p$ at $x = 9$ | −2.305 | −2.337 |
| **$\ln L$** | **−13.08** | **−11.79** |

Model 2 has the higher log-likelihood, so it fits better. (Model 2 is what one EM step produces from Model 1. See Section 7.4.)

---

## 7. The EM algorithm: how the Gaussians are found

### 7.1 The chicken-and-egg problem

- If we knew **which atoms belong to which blob**, finding each blob's centre and covariance would be easy (ordinary mean and covariance).
- If we knew **the blobs**, finding each atom's membership would be easy (responsibilities, Section 5).

We know neither. **EM** (Expectation–Maximisation) solves this by alternating between the two.

### 7.2 Intuition first: the simple version

Atoms at **1, 2, 8, 9**, two centres with a bad first guess at **4 and 6**:

| Round | Assign (each atom picks the nearest centre) | Update (each centre moves to the middle of its atoms) |
|---|---|---|
| 1 | 1, 2 → centre at 4; 8, 9 → centre at 6 | centres move to 1.5 and 8.5 |
| 2 | same groups as before | centres stay at 1.5 and 8.5 → **stop** |

A real GMM does the same, but softly: an atom between two blobs can split itself, for example 60% to one and 40% to the other.

### 7.3 The formulas

**Step 0. Initialise** $\pi_k$, $\boldsymbol\mu_k$, $\boldsymbol\Sigma_k$. scikit-learn uses k-means by default.

**E-step (Expectation).** With the current parameters, compute every responsibility:

$$
\gamma_{ik} = \frac{\pi_k\,\mathcal{N}(\mathbf{y}_i \mid \boldsymbol\mu_k, \boldsymbol\Sigma_k)}{\sum_{j=1}^{K} \pi_j\,\mathcal{N}(\mathbf{y}_i \mid \boldsymbol\mu_j, \boldsymbol\Sigma_j)}
$$

**M-step (Maximisation).** With these responsibilities, update the parameters as **weighted** averages:

$$
N_k = \sum_{i=1}^{N} \gamma_{ik} \qquad \text{(effective number of atoms in Gaussian } k\text{)}
$$

$$
\pi_k^{\text{new}} = \frac{N_k}{N}
$$

$$
\boldsymbol\mu_k^{\text{new}} = \frac{1}{N_k}\sum_{i=1}^{N} \gamma_{ik}\,\mathbf{y}_i
$$

$$
\boldsymbol\Sigma_k^{\text{new}} = \frac{1}{N_k}\sum_{i=1}^{N} \gamma_{ik}\,(\mathbf{y}_i - \boldsymbol\mu_k^{\text{new}})(\mathbf{y}_i - \boldsymbol\mu_k^{\text{new}})^{\mathsf T}
$$

If every $\gamma_{ik}$ were exactly 0 or 1, these would be the ordinary fraction, mean and covariance of the atoms in each blob. The soft version lets each atom count with weight $\gamma_{ik}$.

**Repeat** E and M until $\ln L$ changes by less than a small tolerance.

**Guarantee:** each EM iteration never decreases $\ln L$.

**Caveat:** EM finds a *local* maximum, which depends on the starting guess. So in practice you run it from several starts and keep the best (`n_init` in scikit-learn).

### 7.4 Worked example: one full EM iteration (1D)

Atoms $\{1, 2, 5, 8, 9\}$, $K = 2$. Initial guess: $\mu_1 = 1$, $\mu_2 = 9$, $\sigma_1^2 = \sigma_2^2 = 4$, $\pi_1 = \pi_2 = 0.5$.

**E-step.** The weights and variances are equal, so the prefactors cancel in $\gamma$. Only $e^{-(x-\mu)^2/(2\sigma^2)} = e^{-(x-\mu)^2/8}$ matters.

| $x$ | $e^{-(x-1)^2/8}$ | $e^{-(x-9)^2/8}$ | $\gamma_{i1}$ | $\gamma_{i2}$ |
|---|---|---|---|---|
| 1 | 1 | 0.000335 | 0.9997 | 0.0003 |
| 2 | 0.8825 | 0.002187 | 0.9975 | 0.0025 |
| 5 | 0.1353 | 0.1353 | 0.5 | 0.5 |
| 8 | 0.002187 | 0.8825 | 0.0025 | 0.9975 |
| 9 | 0.000335 | 1 | 0.0003 | 0.9997 |

Example: at $x = 2$, $\gamma_{i1} = 0.8825 / (0.8825 + 0.002187) = 0.9975$.

**M-step for Gaussian 1:**

- $N_1 = 0.9997 + 0.9975 + 0.5 + 0.0025 + 0.0003 = 2.5$
- $\pi_1 = 2.5/5 = 0.5$
- $\mu_1 = \dfrac{1(0.9997) + 2(0.9975) + 5(0.5) + 8(0.0025) + 9(0.0003)}{2.5} = \dfrac{5.5174}{2.5} = 2.207$
- $\sigma_1^2 = \dfrac{0.9997(1.457) + 0.9975(0.043) + 0.5(7.801) + 0.0025(33.56) + 0.0003(46.15)}{2.5} = \dfrac{5.4976}{2.5} = 2.199$

The numbers in brackets are $(x - 2.207)^2$. By symmetry, Gaussian 2 gets $\mu_2 = 7.793$ and $\sigma_2^2 = 2.199$.

**Result:** the centres moved inward from 1 and 9 towards the real groups, the variances shrank from 4 to about 2.2, and $\ln L$ rose from −13.08 to −11.79 (Section 6.3).

---

## 8. Choosing K: why we need AIC and BIC

**The trap:** adding Gaussians **always** raises $\ln\hat{L}$. In the extreme, $K = N$ puts one tiny Gaussian on every atom and gives an enormous likelihood, while learning nothing. This is overfitting, just like a high-degree polynomial passing through every data point.

So we need a score that combines two parts:

$$
\text{score} = \underbrace{-2\ln\hat{L}}_{\text{misfit: falls as } K \text{ grows}} \;+\; \underbrace{\text{penalty}(p)}_{\text{cost: rises as } K \text{ grows}}
$$

- The factor $-2$ is a convention. It turns "higher likelihood is better" into "lower score is better" and makes the scale match standard statistical tests.
- **Lower score = better model.**
- The rule that follows: **add a Gaussian only if it improves the fit by more than its cost.**

AIC and BIC are two choices for the penalty.

---

## 9. Counting parameters, p

Both AIC and BIC need $p$, the number of numbers the model is free to adjust.

For a GMM with $K$ components in $d$ dimensions:

| Part | Count | Why |
|---|---|---|
| Means | $K \cdot d$ | each centre has $d$ coordinates |
| Covariances (full) | $K \cdot \dfrac{d(d+1)}{2}$ | a symmetric $d\times d$ matrix has $d(d+1)/2$ independent entries |
| Weights | $K - 1$ | the weights must sum to 1, so the last one is fixed by the others |

$$
p_{\text{full}} = K d + K\frac{d(d+1)}{2} + (K - 1)
$$

**For $d = 3$:** each centre is 3 numbers and each covariance is $3\cdot4/2 = 6$ numbers, so

$$
p_{\text{full}} = 3K + 6K + K - 1 = 10K - 1
$$

**Other covariance types in scikit-learn** (`covariance_type`), for $d = 3$:

| Type | Shape of each Gaussian | Covariance parameters | Total $p$ ($d = 3$) |
|---|---|---|---|
| `'full'` | any tilted ellipsoid | $K \cdot d(d+1)/2 = 6K$ | $10K - 1$ |
| `'diag'` | ellipsoid aligned with the axes | $K \cdot d = 3K$ | $7K - 1$ |
| `'spherical'` | sphere | $K$ | $5K - 1$ |
| `'tied'` | one shared tilted ellipsoid | $d(d+1)/2 = 6$ | $4K + 5$ |

Each total is: means $3K$ + covariance parameters + weights $(K-1)$.

---

## 10. AIC — Akaike information criterion

### 10.1 Formula

$$
\boxed{\;\text{AIC} = 2p - 2\ln\hat{L}\;}
$$

- $p$ = number of free parameters (Section 9)
- $\ln\hat{L}$ = maximum log-likelihood after fitting (Section 6)
- **Penalty: 2 per parameter**, whatever the number of atoms $N$
- Lower AIC is better

### 10.2 What AIC is trying to do

AIC asks: **which model would best predict new data from the same source?** It is about prediction accuracy, not about finding the "true" number of groups.

### 10.3 The rule in plain numbers

Adding one full-covariance Gaussian in 3D adds 10 parameters, so the penalty rises by $2 \times 10 = 20$. To be worth adding, $-2\ln\hat{L}$ must drop by more than 20, meaning

$$
\Delta\ln\hat{L} > 10 \quad \text{(AIC, } d = 3\text{, full covariance)}
$$

where $\Delta\ln\hat{L}$ is the increase in log-likelihood from the extra Gaussian.

### 10.4 Small-sample version (AICc)

For small datasets there is a corrected version:

$$
\text{AICc} = \text{AIC} + \frac{2p(p+1)}{N - p - 1}
$$

For $N = 13{,}408$ and $p = 29$, the correction is $2\cdot29\cdot30/13378 = 0.13$, which is negligible. So plain AIC is fine for your data.

---

## 11. BIC — Bayesian information criterion

### 11.1 Formula

$$
\boxed{\;\text{BIC} = p\ln N - 2\ln\hat{L}\;}
$$

- $N$ = number of atoms
- **Penalty: $\ln N$ per parameter.** It grows with the size of the dataset.
- Lower BIC is better

### 11.2 What BIC is trying to do

BIC asks: **which model is most probable, given the data?** It is designed to find the *true* number of components. If the data really come from a GMM with $K^\ast$ components, BIC picks $K^\ast$ with probability approaching 1 as $N$ grows. This property is called **consistency**.

### 11.3 The rule in plain numbers

For $N = 13{,}408$: $\ln N = \ln 13408 = 9.504$.

Adding one full-covariance Gaussian in 3D adds 10 parameters, so the penalty rises by $10 \times 9.504 = 95.0$. To be worth adding:

$$
\Delta\ln\hat{L} > \frac{95.0}{2} = 47.5 \quad \text{(BIC, } d = 3\text{, full covariance, } N = 13{,}408\text{)}
$$

---

## 12. AIC vs BIC side by side

### 12.1 The only difference is the penalty per parameter

| | AIC | BIC |
|---|---|---|
| Formula | $2p - 2\ln\hat{L}$ | $p\ln N - 2\ln\hat{L}$ |
| Penalty per parameter | 2 | $\ln N$ |
| Depends on $N$? | no | yes |
| Goal | best prediction of new data | most probable model / true $K$ |
| Tendency | can choose **too many** components | can choose **too few** for small $N$ |
| Needed $\Delta\ln\hat{L}$ per extra Gaussian ($d = 3$, full) | > 10 | > 47.5 (for $N = 13{,}408$) |

**When does BIC penalise more?** When $\ln N > 2$, which means $N > e^2 \approx 7.4$. So for any realistic dataset (8 or more points), **BIC is stricter than AIC** and chooses the same or fewer components. For $N = 13{,}408$, BIC's penalty is $9.504/2 = 4.75$ times larger than AIC's.

### 12.2 Worked example: AIC and BIC disagree

$N = 13{,}408$, $d = 3$, full covariance, $p = 10K - 1$. Suppose the fitted log-likelihoods are as below (illustrative numbers):

| K | $\ln\hat{L}$ | $p$ | $-2\ln\hat{L}$ | AIC $= 2p - 2\ln\hat{L}$ | BIC $= 9.504\,p - 2\ln\hat{L}$ |
|---|---|---|---|---|---|
| 1 | −52,000 | 9 | 104,000 | 104,018 | 104,085.5 |
| 2 | −46,500 | 19 | 93,000 | 93,038 | 93,180.6 |
| 3 | −41,000 | 29 | 82,000 | 82,058 | **82,275.6** ← BIC best |
| 4 | −40,975 | 39 | 81,950 | **82,028** ← AIC best | 82,320.6 |
| 5 | −40,968 | 49 | 81,936 | 82,034 | 82,401.7 |
| 6 | −40,962 | 59 | 81,924 | 82,042 | 82,484.7 |

**Why they disagree.** From $K = 3$ to $K = 4$, $\ln\hat{L}$ improves by $-40{,}975 - (-41{,}000) = 25$.

- AIC needs > 10. Since 25 > 10, **AIC adds the 4th Gaussian.**
- BIC needs > 47.5. Since 25 < 47.5, **BIC refuses it.**

From $K = 4$ to $K = 5$ the improvement is only 7, which is below both thresholds, so AIC stops at 4.

### 12.3 Which one should you use?

- **To find the number of real groups (phases):** use **BIC** as the main criterion. Its consistency is designed for exactly this.
- **Use AIC as an upper bound:** if AIC and BIC agree, you can be confident. If AIC picks more, the extra components are "maybe" and need the physical check.
- **Both count Gaussians, not phases.** A banana-shaped UMAP blob may need two Gaussians. With large $N$ even BIC can add components that only patch a non-Gaussian shape. Always confirm by averaging the original 40 order parameters for each component, and merge components that are physically the same.

---

## 13. Optional: where the AIC and BIC penalties come from

This section explains *why* the penalties are $2p$ and $p\ln N$. You don't need it to use AIC or BIC.

### 13.1 AIC: correcting for optimism

$\ln\hat{L}$ is measured on the **same data** the parameters were fitted to, so it is too optimistic, like grading a student on the exact questions they practised. Akaike showed that, for large $N$, the log-likelihood the model would get on *new* data from the same source is on average smaller by about $p$:

$$
\text{expected log-likelihood on new data} \approx \ln\hat{L} - p
$$

Multiplying by $-2$ (the convention from Section 8):

$$
-2(\ln\hat{L} - p) = 2p - 2\ln\hat{L} = \text{AIC}
$$

So the AIC penalty is simply the correction for the model fitting its own data too well. Each parameter buys about one unit of false optimism in $\ln\hat{L}$.

### 13.2 BIC: the probability of the model

Bayesian statistics compares models by the **evidence**: the probability of the data given the model, averaged over all possible parameter values, written $P(\text{data} \mid \text{model})$. For large $N$, an approximation called the Laplace approximation gives

$$
\ln P(\text{data} \mid \text{model}) \approx \ln\hat{L} - \frac{p}{2}\ln N + (\text{terms that don't grow with } N)
$$

Multiplying by $-2$ and dropping the small terms:

$$
-2\ln P(\text{data} \mid \text{model}) \approx p\ln N - 2\ln\hat{L} = \text{BIC}
$$

**Why $\ln N$?** With more data, each parameter is pinned down more precisely. Its plausible range shrinks roughly like $1/\sqrt{N}$. A model with an extra parameter has to "spread its bets" over a range of values that the data then narrows sharply, and that costs about $\tfrac12\ln N$ in log-evidence per parameter. This is why BIC becomes stricter as $N$ grows.

---

## 14. Practical recipe and scikit-learn

### 14.1 Recipe

1. Standardise the 40 order parameters (each to mean 0, variance 1), so no parameter dominates just because its numbers are larger.
2. UMAP to 3D. For clustering use `min_dist=0.0`, and fix `random_state`.
3. Fit GMMs for $K = 1$ to 8, with `covariance_type="full"` and `n_init=5` or more.
4. Compute BIC (and AIC) for each $K$. Plot both against $K$.
5. Choose $K$ at the BIC minimum (or the "elbow" if the curve keeps falling slowly).
6. Physical check: average the 40 order parameters per component, compare with known sheet/chain/drop values, view in OVITO, and merge components that are the same phase.
7. Robustness: repeat with a different UMAP `random_state`. The answer should not change.

### 14.2 scikit-learn ↔ formulas

| scikit-learn | Formula / meaning |
|---|---|
| `gm.weights_` | $\pi_k$ |
| `gm.means_` | $\boldsymbol\mu_k$ (shape $K \times 3$) |
| `gm.covariances_` | $\boldsymbol\Sigma_k$ (shape $K \times 3 \times 3$ for `'full'`) |
| `gm.predict_proba(Y)` | $\gamma_{ik}$ (shape $N \times K$) |
| `gm.predict(Y)` | $\arg\max_k \gamma_{ik}$ (hard label) |
| `gm.score(Y)` | $\ln\hat{L}/N$ (average log-likelihood per atom) |
| `gm.aic(Y)` | $2p - 2\ln\hat{L}$ |
| `gm.bic(Y)` | $p\ln N - 2\ln\hat{L}$ |
| `n_init` | number of EM runs from different starts (keeps the best) |
| `reg_covar` | small number added to the diagonal of each $\boldsymbol\Sigma_k$ to stop it becoming singular |
| `max_iter`, `tol` | EM stops after `max_iter` iterations or when the change in average $\ln L$ is below `tol` |

### 14.3 Code

```python
import numpy as np
from sklearn.mixture import GaussianMixture

# Y = 3D UMAP output, shape (N_atoms, 3)
Ks = range(1, 9)
aics, bics = [], []
for K in Ks:
    gm = GaussianMixture(n_components=K, covariance_type="full",
                         n_init=5, random_state=0).fit(Y)
    aics.append(gm.aic(Y))
    bics.append(gm.bic(Y))

print("K   AIC        BIC")
for K, a, b in zip(Ks, aics, bics):
    print(f"{K}  {a:10.1f} {b:10.1f}")
print("AIC picks K =", Ks[int(np.argmin(aics))])
print("BIC picks K =", Ks[int(np.argmin(bics))])
```

### 14.4 Caveats specific to GMM on UMAP output

- **Shapes are UMAP's creation.** $\boldsymbol\mu_k$ and $\boldsymbol\Sigma_k$ live in UMAP coordinates and have no physical meaning. Interpret components in the original 40-parameter space.
- **Distances between far-apart blobs are not reliable in UMAP.** Only "which atoms group together" is trustworthy.
- **Gaussians ≠ phases.** See Section 12.3.

---

## 15. Formula cheat sheet

| Quantity | Formula |
|---|---|
| 3D Gaussian | $\mathcal{N}(\mathbf{y} \mid \boldsymbol\mu, \boldsymbol\Sigma) = \dfrac{1}{(2\pi)^{3/2}\sqrt{\det\boldsymbol\Sigma}}\exp\!\left(-\tfrac12 d_M^2\right)$ |
| Mahalanobis distance | $d_M^2 = (\mathbf{y}-\boldsymbol\mu)^{\mathsf T}\boldsymbol\Sigma^{-1}(\mathbf{y}-\boldsymbol\mu)$ |
| GMM density | $p(\mathbf{y}) = \sum_{k=1}^{K}\pi_k\,\mathcal{N}(\mathbf{y} \mid \boldsymbol\mu_k, \boldsymbol\Sigma_k)$, with $\sum_{k=1}^{K}\pi_k = 1$ |
| Responsibility | $\gamma_{ik} = \dfrac{\pi_k\,\mathcal{N}(\mathbf{y}_i \mid \boldsymbol\mu_k, \boldsymbol\Sigma_k)}{\sum_{j=1}^{K}\pi_j\,\mathcal{N}(\mathbf{y}_i \mid \boldsymbol\mu_j, \boldsymbol\Sigma_j)}$ |
| Log-likelihood | $\ln L = \sum_{i=1}^{N}\ln p(\mathbf{y}_i)$ |
| Effective count | $N_k = \sum_{i=1}^{N}\gamma_{ik}$ |
| M-step weight | $\pi_k = N_k / N$ |
| M-step mean | $\boldsymbol\mu_k = \frac{1}{N_k}\sum_{i=1}^{N}\gamma_{ik}\,\mathbf{y}_i$ |
| M-step covariance | $\boldsymbol\Sigma_k = \frac{1}{N_k}\sum_{i=1}^{N}\gamma_{ik}(\mathbf{y}_i-\boldsymbol\mu_k)(\mathbf{y}_i-\boldsymbol\mu_k)^{\mathsf T}$ |
| Parameters (full, $d$ dims) | $p = Kd + K\frac{d(d+1)}{2} + K - 1$ ($= 10K - 1$ for $d = 3$) |
| AIC | $2p - 2\ln\hat{L}$ |
| AICc | $\text{AIC} + \dfrac{2p(p+1)}{N-p-1}$ |
| BIC | $p\ln N - 2\ln\hat{L}$ |
| Extra Gaussian worth it (AIC) | $\Delta\ln\hat{L} > \Delta p$ |
| Extra Gaussian worth it (BIC) | $\Delta\ln\hat{L} > \tfrac12\,\Delta p\,\ln N$ |

Here $\Delta p$ is the number of parameters one extra Gaussian adds (10 for $d = 3$, full covariance).

---

## 16. Practice problems

Try each one before opening the answer.

### Problem 1: counting parameters

How many free parameters does a GMM with $K = 4$ components in $d = 3$ have with (a) `'full'` and (b) `'diag'` covariance?

<details>
<summary>Answer</summary>

(a) Full: $p = 10K - 1 = 10(4) - 1 = 39$. Check: means $4\times3 = 12$, covariances $4\times6 = 24$, weights $4 - 1 = 3$; $12 + 24 + 3 = 39$.

(b) Diag: $p = 7K - 1 = 7(4) - 1 = 27$. Check: means 12, covariances $4\times3 = 12$, weights 3; $12 + 12 + 3 = 27$.

</details>

### Problem 2: AIC vs BIC

$N = 1000$ atoms, $d = 3$, full covariance. Fitting gives $\ln\hat{L} = -3000$ for $K = 2$ and $\ln\hat{L} = -2985$ for $K = 3$. Compute AIC and BIC for both. Which $K$ does each choose? ($\ln 1000 = 6.908$.)

<details>
<summary>Answer</summary>

$p = 19$ for $K = 2$ and $p = 29$ for $K = 3$.

- AIC($K=2$) $= 2(19) - 2(-3000) = 38 + 6000 = 6038$
- AIC($K=3$) $= 2(29) - 2(-2985) = 58 + 5970 = 6028$ → **AIC chooses $K = 3$**
- BIC($K=2$) $= 19(6.908) + 6000 = 131.3 + 6000 = 6131.3$
- BIC($K=3$) $= 29(6.908) + 5970 = 200.3 + 5970 = 6170.3$ → **BIC chooses $K = 2$**

Shortcut: $\Delta\ln\hat{L} = 15$. AIC needs > 10 (yes). BIC needs > $\tfrac12 \times 10 \times 6.908 = 34.5$ (no).

</details>

### Problem 3: responsibility with unequal weights

1D, two Gaussians: $\pi_1 = 0.7$, $\pi_2 = 0.3$, $\mu_1 = 2$, $\mu_2 = 8$, $\sigma_1 = \sigma_2 = 2$.
(a) Find $\gamma_1$ and $\gamma_2$ at $x = 5$.
(b) Find the $x$ where $\gamma_1 = \gamma_2$.

<details>
<summary>Answer</summary>

(a) $x = 5$ is 3 units from each mean, and the widths are equal, so $\mathcal{N}_1(5) = \mathcal{N}_2(5)$ and they cancel:
$\gamma_1 = \dfrac{0.7}{0.7 + 0.3} = 0.7$, $\quad \gamma_2 = 0.3$.

(b) $\gamma_1 = \gamma_2$ when $\pi_1\mathcal{N}_1 = \pi_2\mathcal{N}_2$. The prefactors are equal, so
$0.7\,e^{-(x-2)^2/8} = 0.3\,e^{-(x-8)^2/8}$.
Take ln: $\ln(0.7/0.3) = \dfrac{(x-2)^2 - (x-8)^2}{8}$.
Expand: $(x-2)^2 - (x-8)^2 = (x^2 - 4x + 4) - (x^2 - 16x + 64) = 12x - 60$.
So $0.8473 = (12x - 60)/8$, giving $12x - 60 = 6.778$ and $x = 5.565$.

The boundary moves away from the heavier Gaussian (from 5 to 5.565): the bigger blob claims more of the territory.

</details>

### Problem 4: one M-step

Atoms at $0, 4, 10$ with responsibilities for Gaussian 1 of $\gamma = 1, 0.5, 0$. Compute $N_1$, $\mu_1$ and $\sigma_1^2$.

<details>
<summary>Answer</summary>

- $N_1 = 1 + 0.5 + 0 = 1.5$
- $\mu_1 = \dfrac{1(0) + 0.5(4) + 0(10)}{1.5} = \dfrac{2}{1.5} = 1.333$
- $\sigma_1^2 = \dfrac{1(0 - 1.333)^2 + 0.5(4 - 1.333)^2 + 0}{1.5} = \dfrac{1.778 + 0.5(7.111)}{1.5} = \dfrac{1.778 + 3.556}{1.5} = \dfrac{5.333}{1.5} = 3.556$

</details>

### Problem 5: interpretation

BIC chooses $K = 4$, AIC chooses $K = 6$. Colouring the atoms shows that components 2 and 4 together form one smooth blob, and their average order parameters are nearly identical. How many phases do you report, and what do you say about AIC's choice?

<details>
<summary>Answer</summary>

Report **3 phases**: merge components 2 and 4, since BIC's 4 Gaussians describe only 3 physically distinct environments. AIC's 6 is consistent with its tendency to add components when $N$ is large. The extra components most likely patch non-Gaussian blob shapes rather than reveal new phases. Check them the same way (order-parameter averages, OVITO) before claiming anything new.

</details>
