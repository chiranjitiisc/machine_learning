# The Multivariate Gaussian Distribution — Notes

These notes build the multivariate Gaussian from scratch, in this order:

1. Why we need a multivariable distribution
2. Covariance
3. The covariance matrix
4. Correlation
5. The multivariate Gaussian formula
6. Geometry: eigenvectors and eigenvalues of Σ
7. A complete worked example
8. Where this shows up in MD, statistical mechanics and GMM clustering
9. Practice problems

Every symbol is defined when it first appears.

---

## Lesson 1: What is a multivariable Gaussian distribution?

### 1.1 Recall the 1D Gaussian

$$
p(x)=\frac{1}{\sqrt{2\pi\sigma^2}}\,e^{-\frac{(x-\mu)^2}{2\sigma^2}}
$$

| Symbol | Meaning |
|---|---|
| $x$ | the random variable |
| $\mu$ | mean: where the peak sits |
| $\sigma^2$ | variance: how spread out the distribution is ($\sigma$ = standard deviation) |
| $p(x)$ | probability density at $x$ |

Two things to notice:

- The exponent $(x-\mu)^2/\sigma^2$ is the squared distance from the mean, **measured in units of σ**. The Gaussian only cares about "how many standard deviations away am I?"
- The prefactor $1/\sqrt{2\pi\sigma^2}$ only makes the total area equal to 1.

**MD example.** Collect the x-velocity $v_x$ of 10,000 atoms. Many atoms have $v_x$ near zero, some are positive, some negative, and very few are extremely large. A histogram of $v_x$ gives a Gaussian. Here we study the distribution of **one** variable.

### 1.2 Two variables

Now measure two velocity components for every atom:

$$
\mathbf{v}=(v_x,v_y)
$$

| Atom | $v_x$ | $v_y$ |
|---|---|---|
| 1 | 1.2 | 0.5 |
| 2 | −0.8 | 1.1 |
| 3 | 0.3 | −0.4 |
| 4 | 1.5 | 1.8 |
| 5 | −1.1 | −0.9 |

The question changes from

> "What is the probability of observing a particular $v_x$?"

to

> "What is the probability of observing a particular **combination** of $v_x$ AND $v_y$?"

That is the basic idea of a multivariable probability distribution: we study several variables together, not one at a time.

### 1.3 Visualising two variables

Plot $v_x$ on the horizontal axis and $v_y$ on the vertical axis, with one dot per atom. Most dots cluster near the centre and fewer lie far away. This makes a two-dimensional bell shape: **in 1D the Gaussian is a bell, in 2D it is a hill.**

| 1D Gaussian | 2D Gaussian |
|---|---|
| One variable | Two variables |
| Bell-shaped curve | Bell-shaped surface (a hill) |
| Density along a line | Density over a plane |
| Mean is a point on a line | Mean is a point on a plane |

- **Bivariate** = two variables.
- **Multivariate** = two or more variables.

### 1.4 The mean in two dimensions

For two variables we need two means, $\mu_x$ (average of $x$) and $\mu_y$ (average of $y$). We stack them into a **mean vector**:

$$
\boldsymbol{\mu}=\begin{pmatrix}\mu_x\\ \mu_y\end{pmatrix}
$$

Example: $\mu_x=2,\ \mu_y=3 \Rightarrow \boldsymbol{\mu}=(2,3)^{\mathsf T}$. The peak of the hill sits at the point $(2,3)$.

### 1.5 Spread in two dimensions

Each variable has its own variance, $\sigma_x^2$ and $\sigma_y^2$, because the spread along $x$ can differ from the spread along $y$.

- $\sigma_x^2=4,\ \sigma_y^2=1$: the hill is stretched horizontally.
- $\sigma_x^2=\sigma_y^2$ (and no correlation): the contours are circles.

### 1.6 What if the variables are related?

Take $x_1$ = height and $x_2$ = weight of a person. Taller people tend to weigh more, so the variables are **correlated**:

- **Positive correlation:** both tend to increase together.
- **Zero correlation:** no *linear* relationship.
- **Negative correlation:** one tends to decrease as the other increases.

The two separate variances **cannot** describe this. We need a new quantity: **covariance**.

### Check your understanding (Lesson 1)

1. In a 1D Gaussian, how many variables are we studying? **One.**
2. If we have $x$ and $y$ together, where does the distribution live? **On a two-dimensional plane**, because every observation is a pair $(x,y)$.
3. Taller people generally weigh more. What does this indicate? **Positive correlation.**

---

## Lesson 2: Covariance

### 2.1 The idea from data

| Person | Height (cm) | Weight (kg) |
|---|---|---|
| A | 150 | 45 |
| B | 160 | 52 |
| C | 170 | 60 |
| D | 180 | 68 |
| E | 190 | 75 |

Weight increases with height: a positive relationship. If the weight column were reversed (75, 68, 60, 52, 45), it would be a negative relationship. Covariance is the number that tells these two cases apart.

### 2.2 Deviations from the mean

The mean of a variable $x$ is

$$
\bar{x}=\frac{1}{N}\sum_{i=1}^{N}x_i
$$

where $N$ = number of observations, $x_i$ = observation $i$, and $\bar{x}$ = average.

For two variables we have two means, $\bar{x}_1$ and $\bar{x}_2$. For each observation $i$, compute how far it is from each mean:

$$
(x_{1,i}-\bar{x}_1) \quad\text{and}\quad (x_{2,i}-\bar{x}_2)
$$

These are the **deviations from the mean**. Then multiply them:

$$
(x_{1,i}-\bar{x}_1)(x_{2,i}-\bar{x}_2)
$$

### 2.3 Why multiplication works

| Case | Signs | Product | Meaning |
|---|---|---|---|
| A: both above their means | $(+)(+)$ | $+$ | move together |
| B: both below their means | $(-)(-)$ | $+$ | move together |
| C: one above, one below | $(+)(-)$ | $-$ | move oppositely |

The sign of the product tells us whether that observation supports "together" or "opposite".

### 2.4 The covariance equation

Average all the products:

$$
\boxed{\operatorname{Cov}(x_1,x_2)=\frac{1}{N}\sum_{i=1}^{N}(x_{1,i}-\bar{x}_1)(x_{2,i}-\bar{x}_2)}
$$

| Symbol | Meaning |
|---|---|
| $N$ | total number of observations |
| $x_{1,i}$ | first variable, observation $i$ |
| $x_{2,i}$ | second variable, observation $i$ |
| $\bar{x}_1,\ \bar{x}_2$ | means of the two variables |
| $\sum$ | add the products over all observations |

For a **sample** (rather than the whole population) we usually divide by $N-1$ instead of $N$. These notes use $N$ throughout.

### 2.5 Worked example

| Obs. | $x_1$ | $x_2$ |
|---|---|---|
| 1 | 1 | 2 |
| 2 | 2 | 4 |
| 3 | 3 | 6 |

**Step 1: means.** $\bar{x}_1 = (1+2+3)/3 = 2$, $\ \bar{x}_2 = (2+4+6)/3 = 4$

**Step 2: deviations.**

| Obs. | $x_1-\bar{x}_1$ | $x_2-\bar{x}_2$ |
|---|---|---|
| 1 | −1 | −2 |
| 2 | 0 | 0 |
| 3 | +1 | +2 |

**Step 3: products.** $(-1)(-2)=2,\quad (0)(0)=0,\quad (1)(2)=2$

**Step 4: average.**

$$
\operatorname{Cov}(x_1,x_2)=\frac{2+0+2}{3}=\boxed{\tfrac43}
$$

The covariance is positive, so the variables increase together.

### 2.6 Sign of covariance

- $\operatorname{Cov}>0$: variables tend to move together.
- $\operatorname{Cov}<0$: variables tend to move oppositely.
- $\operatorname{Cov}=0$: no *linear* relationship. A nonlinear relationship can still exist (for example $x_2 = x_1^2$ with $x_1$ symmetric about 0 gives zero covariance).

### 2.7 Variance is a special case of covariance

$$
\operatorname{Var}(x_1)=\frac{1}{N}\sum_{i=1}^{N}(x_{1,i}-\bar{x}_1)^2
\qquad
\operatorname{Cov}(x_1,x_1)=\frac{1}{N}\sum_{i=1}^{N}(x_{1,i}-\bar{x}_1)(x_{1,i}-\bar{x}_1)
$$

These are identical, so

$$
\boxed{\operatorname{Cov}(x_1,x_1)=\operatorname{Var}(x_1)}
$$

This is what lets us build the covariance matrix.

### Practice problem (Lesson 2), solved

| Obs. | $x_1$ | $x_2$ |
|---|---|---|
| 1 | 1 | 3 |
| 2 | 2 | 2 |
| 3 | 3 | 1 |

**Means:** $\bar{x}_1 = 2,\ \bar{x}_2 = 2$

**Deviations:** $(-1,+1),\ (0,0),\ (+1,-1)$

**Products:** $-1,\ 0,\ -1$ → **sum = −2**

**Average:**

$$
\operatorname{Cov}(x_1,x_2)=\frac{-1+0-1}{3}=\boxed{-\tfrac23}
$$

> **Watch out:** −2 is the *sum* of the products, not the covariance. You still have to divide by $N = 3$. The answer is $-2/3$.

The negative covariance means that when $x_1$ increases, $x_2$ decreases.

---

## Lesson 3: The covariance matrix

### 3.1 Two variables

For $\mathbf{x}=(x_1,x_2)^{\mathsf T}$, put all variances and covariances into one matrix:

$$
\boxed{\Sigma=\begin{pmatrix}\operatorname{Var}(x_1)&\operatorname{Cov}(x_1,x_2)\\ \operatorname{Cov}(x_2,x_1)&\operatorname{Var}(x_2)\end{pmatrix}}
$$

$\Sigma$ (capital sigma) is the **covariance matrix**. In general, entry $(i,j)$ is $\Sigma_{ij}=\operatorname{Cov}(x_i,x_j)$.

- **Diagonal** entries: variances (the spread of each variable on its own).
- **Off-diagonal** entries: covariances (how pairs vary together).

### 3.2 Why Σ is symmetric

$$
\operatorname{Cov}(x_2,x_1)=\frac{1}{N}\sum_{i}(x_{2,i}-\bar{x}_2)(x_{1,i}-\bar{x}_1)=\operatorname{Cov}(x_1,x_2)
$$

because $a\times b=b\times a$. So $\boxed{\Sigma=\Sigma^{\mathsf T}}$: a **symmetric matrix**.

### 3.3 Building Σ from data

Use the Lesson 2 practice data: $(1,3),(2,2),(3,1)$, with $\bar{x}_1=\bar{x}_2=2$ and $\operatorname{Cov}(x_1,x_2)=-2/3$.

$$
\operatorname{Var}(x_1)=\frac{(-1)^2+0^2+1^2}{3}=\frac23
\qquad
\operatorname{Var}(x_2)=\frac{1^2+0^2+(-1)^2}{3}=\frac23
$$

$$
\boxed{\Sigma=\begin{pmatrix}\tfrac23&-\tfrac23\\[2pt]-\tfrac23&\tfrac23\end{pmatrix}}
$$

> **Important subtlety: this Σ is singular.**
> $\det\Sigma = \tfrac23\cdot\tfrac23-\left(-\tfrac23\right)^2=\tfrac49-\tfrac49=0$.
> All three points lie exactly on the line $x_1+x_2=4$, so the data has **zero spread** in one direction. The eigenvalues are $\tfrac43$ (along $(1,-1)/\sqrt2$) and $0$ (along $(1,1)/\sqrt2$). The "ellipse" collapses to a line segment, and $\Sigma^{-1}$ does not exist. As Lesson 5 shows, the Gaussian formula needs $\Sigma^{-1}$, so **this data cannot define a proper 2D Gaussian density**. (Lesson 4 shows its correlation is exactly −1.)

### 3.4 Shape is controlled by Σ

| Σ | Contours |
|---|---|
| $\begin{pmatrix}2&0\\0&2\end{pmatrix}$ | circles (no correlation, equal spread) |
| $\begin{pmatrix}2&1\\1&2\end{pmatrix}$ | ellipse tilted up (positive covariance) |
| $\begin{pmatrix}2&-1\\-1&2\end{pmatrix}$ | ellipse tilted down (negative covariance) |

A covariance matrix cannot be any set of numbers you like:

- **Positive semidefinite** (all eigenvalues ≥ 0): required for *any* covariance matrix. A variance in any direction can't be negative.
- **Positive definite** (all eigenvalues > 0): required for a proper Gaussian *density*, because we need $\Sigma^{-1}$ and $\det\Sigma>0$. The singular matrix in 3.3 is semidefinite but not definite.

### 3.5 Three or more variables

$$
\Sigma=\begin{pmatrix}
\sigma_1^2 & \operatorname{Cov}(x_1,x_2) & \operatorname{Cov}(x_1,x_3)\\
\operatorname{Cov}(x_2,x_1) & \sigma_2^2 & \operatorname{Cov}(x_2,x_3)\\
\operatorname{Cov}(x_3,x_1) & \operatorname{Cov}(x_3,x_2) & \sigma_3^2
\end{pmatrix}
$$

- 3 variances on the diagonal.
- 6 off-diagonal entries = 3 unique covariances, each appearing twice.
- For $d$ variables, Σ is $d\times d$, with $d$ variances and $d(d-1)/2$ unique covariances.

### Check your understanding (Lesson 3)

For $\Sigma=\begin{pmatrix}4&2\\2&9\end{pmatrix}$, what does 4 represent? **The variance of $x_1$.** (9 is the variance of $x_2$, and 2 is their covariance.)

---

## Lesson 4: From covariance to correlation

### 4.1 The problem with covariance alone

Covariance carries **units**. For the height–weight table in 2.1:

- Height deviations: −20, −10, 0, 10, 20 cm (mean 170 cm)
- Weight deviations: −15, −8, 0, 8, 15 kg (mean 60 kg)
- Products: 300, 80, 0, 80, 300 → sum 760
- $\operatorname{Cov} = 760/5 = 152\ \text{cm·kg}$

Measure height in **metres** instead and every height deviation shrinks by 100, so $\operatorname{Cov} = 1.52\ \text{m·kg}$. The relationship hasn't changed, but the number dropped 100×. So covariance alone can't tell you *how strong* a relationship is.

### 4.2 The correlation coefficient

Divide by both standard deviations to cancel the units:

$$
\boxed{\rho_{12}=\frac{\operatorname{Cov}(x_1,x_2)}{\sigma_1\,\sigma_2}}
\qquad -1\le\rho_{12}\le 1
$$

| ρ | Meaning |
|---|---|
| +1 | perfect positive linear relationship (all points on a rising line) |
| 0 | no linear relationship |
| −1 | perfect negative linear relationship (all points on a falling line) |

Rearranged, this gives the form used for building Σ:

$$
\Sigma_{12}=\rho_{12}\,\sigma_1\sigma_2
$$

### 4.3 Numerical checks

**Height–weight:**
$\operatorname{Var}(h) = (400+100+0+100+400)/5 = 200\ \text{cm}^2$,
$\operatorname{Var}(w) = (225+64+0+64+225)/5 = 115.6\ \text{kg}^2$

$$
\rho=\frac{152}{\sqrt{200\times115.6}}=\frac{152}{\sqrt{23120}}=\frac{152}{152.05}=0.9997
$$

In metres: $\operatorname{Var}(h)=0.02\ \text{m}^2$, so $\rho = 1.52/\sqrt{0.02\times115.6} = 1.52/1.5205 = 0.9997$. Same value, so correlation does not depend on units.

**Lesson 2 example** $(1,2),(2,4),(3,6)$: $\operatorname{Var}(x_1)=2/3$, $\operatorname{Var}(x_2)=(4+0+4)/3=8/3$, $\operatorname{Cov}=4/3$

$$
\rho=\frac{4/3}{\sqrt{(2/3)(8/3)}}=\frac{4/3}{\sqrt{16/9}}=\frac{4/3}{4/3}=1
$$

Perfect positive correlation, as expected, since $x_2 = 2x_1$ exactly.

**Lesson 3 data** $(1,3),(2,2),(3,1)$: $\rho = \dfrac{-2/3}{\sqrt{(2/3)(2/3)}} = -1$. Perfect negative correlation, which is why that Σ was singular. **In 2D, $|\rho| = 1 \iff \det\Sigma = 0$.**

---

## Lesson 5: The multivariate Gaussian formula

### 5.1 Independent variables first

If $x_1$ and $x_2$ are **independent**, the joint density is the product of two 1D Gaussians:

$$
p(x_1,x_2)=\frac{1}{2\pi\sigma_1\sigma_2}\exp\!\left(-\frac12\left[\frac{(x_1-\mu_1)^2}{\sigma_1^2}+\frac{(x_2-\mu_2)^2}{\sigma_2^2}\right]\right)
$$

Its contours are ellipses **aligned with the axes** (circles if $\sigma_1=\sigma_2$). Here Σ is diagonal: $\Sigma=\begin{pmatrix}\sigma_1^2&0\\0&\sigma_2^2\end{pmatrix}$.

### 5.2 General (correlated) case

With vectors $\mathbf{x}=(x_1,\dots,x_d)^{\mathsf T}$, $\boldsymbol\mu=(\mu_1,\dots,\mu_d)^{\mathsf T}$ and a $d\times d$ covariance matrix Σ:

$$
\boxed{p(\mathbf{x})=\frac{1}{(2\pi)^{d/2}\sqrt{\det\Sigma}}\exp\!\left(-\tfrac12(\mathbf{x}-\boldsymbol\mu)^{\mathsf T}\,\Sigma^{-1}\,(\mathbf{x}-\boldsymbol\mu)\right)}
$$

| Symbol | Meaning |
|---|---|
| $d$ | number of variables (dimensions) |
| $\mathbf{x}-\boldsymbol\mu$ | displacement vector from the mean |
| $\Sigma^{-1}$ | inverse of the covariance matrix |
| $\det\Sigma$ | determinant of Σ |
| $^{\mathsf T}$ | transpose (turns a column vector into a row vector) |

Notation: $\mathbf{x}\sim\mathcal{N}(\boldsymbol\mu,\Sigma)$.

### 5.3 Term-by-term comparison with 1D

| 1D | d-dimensional |
|---|---|
| $\sigma^2$ | $\Sigma$ |
| $1/\sigma^2$ | $\Sigma^{-1}$ |
| $(x-\mu)^2/\sigma^2$ | $(\mathbf{x}-\boldsymbol\mu)^{\mathsf T}\Sigma^{-1}(\mathbf{x}-\boldsymbol\mu)$ |
| $\sqrt{2\pi\sigma^2}$ | $(2\pi)^{d/2}\sqrt{\det\Sigma}$ |

Set $d=1$ and $\Sigma=\sigma^2$, and the formula reduces to the 1D Gaussian. If Σ is diagonal, it reduces to the independent product in 5.1.

### 5.4 Mahalanobis distance

The quantity in the exponent is the squared **Mahalanobis distance**:

$$
d_M^2=(\mathbf{x}-\boldsymbol\mu)^{\mathsf T}\Sigma^{-1}(\mathbf{x}-\boldsymbol\mu)
$$

It is the multidimensional version of "how many σ away am I". It accounts for the spread being different in different directions, and for correlation. So $p(\mathbf{x})\propto e^{-d_M^2/2}$, and every contour of constant probability is a surface of constant $d_M$.

For 2D, the inverse is easy:

$$
\Sigma=\begin{pmatrix}a&b\\b&c\end{pmatrix}\ \Rightarrow\ \Sigma^{-1}=\frac{1}{ac-b^2}\begin{pmatrix}c&-b\\-b&a\end{pmatrix}
$$

This is why $\det\Sigma = ac-b^2$ must be nonzero (and positive).

---

## Lesson 6: Geometry — eigenvectors and eigenvalues of Σ

Since Σ is symmetric, it has an eigendecomposition with orthogonal eigenvectors:

$$
\Sigma = V\Lambda V^{\mathsf T}
$$

| Symbol | Meaning |
|---|---|
| $V$ | matrix whose columns are the eigenvectors $\mathbf{e}_i$ (orthonormal) |
| $\Lambda$ | diagonal matrix of eigenvalues $\lambda_i$ |

Interpretation:

- **Eigenvectors** = directions of the ellipse's axes (the "principal axes").
- **Eigenvalues** = variances *along* those directions. The $d_M=1$ contour has semi-axis $\sqrt{\lambda_i}$ along $\mathbf{e}_i$, and the $d_M=k$ contour has semi-axis $k\sqrt{\lambda_i}$.
- $\det\Sigma=\prod_i\lambda_i$, which measures the "volume" the distribution occupies.
- If any $\lambda_i=0$, the distribution is flat in that direction (the singular case of 3.3).

**Key insight:** a correlated Gaussian is just an independent Gaussian, rotated. In coordinates aligned with the eigenvectors, the correlation disappears and Σ becomes the diagonal matrix Λ.

A quick shortcut for $d_M$: if the displacement $\mathbf{x}-\boldsymbol\mu$ points exactly along eigenvector $\mathbf{e}_i$ with length $L$, then $d_M^2 = L^2/\lambda_i$.

For a 2×2 matrix $\begin{pmatrix}a&b\\b&c\end{pmatrix}$:

$$
\lambda_{1,2}=\frac{a+c}{2}\pm\sqrt{\left(\frac{a-c}{2}\right)^2+b^2},
\qquad
\theta=\tfrac12\operatorname{atan2}(2b,\ a-c)
$$

where $\theta$ is the angle of the major axis from the $x_1$ axis.

---

## Lesson 7: Complete worked example

Take $d=2$, $\boldsymbol\mu=(0,0)$, and

$$
\Sigma=\begin{pmatrix}2&1\\1&2\end{pmatrix}
$$

Variances are 2 and 2, covariance is 1, so $\rho=1/\sqrt{2\cdot2}=0.5$.

**Determinant:** $\det\Sigma=2\cdot2-1\cdot1=3$

**Inverse:** $\Sigma^{-1}=\dfrac13\begin{pmatrix}2&-1\\-1&2\end{pmatrix}$

**Eigen-analysis:** $\lambda_1=3$ along $(1,1)/\sqrt2$ and $\lambda_2=1$ along $(1,-1)/\sqrt2$. The ellipse is stretched along the 45° diagonal, with $d_M=1$ semi-axes $\sqrt3\approx1.73$ and $1$. Check: $\lambda_1\lambda_2=3=\det\Sigma$ ✓.

**Prefactor:**

$$
\frac{1}{2\pi\sqrt3}=\frac{1}{6.2832\times1.7321}=\frac{1}{10.883}=0.09189
$$

Now compare two points that are the **same ordinary distance** ($\sqrt2$) from the mean.

**Point A = (1, 1)**

- $\Sigma^{-1}\mathbf{x}=\tfrac13(2-1,\,-1+2)=\tfrac13(1,1)$
- $d_M^2=(1,1)\cdot\tfrac13(1,1)=\tfrac23=0.667\ \Rightarrow\ d_M=0.82$
- $p=0.09189\times e^{-0.333}=0.09189\times0.7165=\mathbf{0.0658}$

**Point B = (1, −1)**

- $\Sigma^{-1}\mathbf{x}=\tfrac13(2+1,\,-1-2)=(1,-1)$
- $d_M^2=(1,-1)\cdot(1,-1)=2\ \Rightarrow\ d_M=1.41$
- $p=0.09189\times e^{-1}=0.09189\times0.3679=\mathbf{0.0338}$

**Result:** A is about **twice as likely** as B ($0.0658/0.0338=1.95=e^{2/3}$), even though both are the same distance from the mean. A lies along the high-variance (stretched) direction, and B lies against the correlation.

**Eigen-shortcut check:** A lies along $\mathbf{e}_1$ with length $\sqrt2$, so $d_M^2=2/3$ ✓. B lies along $\mathbf{e}_2$, so $d_M^2=2/1=2$ ✓.

---

## Lesson 8: Where this shows up in your work

### 8.1 Gaussian mixture models (UMAP + GMM clustering)

A GMM models the data as a weighted sum of $K$ multivariate Gaussians:

$$
p(\mathbf{x})=\sum_{k=1}^{K}\pi_k\,\mathcal{N}(\mathbf{x}\mid\boldsymbol\mu_k,\Sigma_k)
$$

| Symbol | Meaning |
|---|---|
| $K$ | number of clusters |
| $\pi_k$ | weight of cluster $k$ (fraction of points in it, $\sum_k\pi_k=1$) |
| $\boldsymbol\mu_k$ | centre of cluster $k$ (for example in UMAP space) |
| $\Sigma_k$ | size, shape and tilt of cluster $k$ |

scikit-learn's `covariance_type` controls how much freedom each $\Sigma_k$ has:

| `covariance_type` | $\Sigma_k$ | Contour shape |
|---|---|---|
| `'full'` | any symmetric positive-definite matrix | tilted ellipses |
| `'diag'` | diagonal only (off-diagonals = 0) | axis-aligned ellipses |
| `'spherical'` | $\sigma_k^2 I$ | circles |
| `'tied'` | one full Σ shared by all clusters | same tilted ellipse everywhere |

A point is assigned to the cluster with the highest $\pi_k\,\mathcal{N}(\mathbf{x}\mid\boldsymbol\mu_k,\Sigma_k)$: essentially the smallest Mahalanobis distance, corrected by weight and determinant. It is **not** simply the nearest centre in Euclidean distance.

### 8.2 Statistical mechanics near an energy minimum

Configurations follow the Boltzmann distribution:

$$
p(\mathbf{x})\propto e^{-U(\mathbf{x})/k_BT}
$$

where $U$ = potential energy, $k_B$ = Boltzmann constant, $T$ = temperature.

Near a minimum $\mathbf{x}_0$, expand $U$ to second order (harmonic approximation):

$$
U(\mathbf{x})\approx U_0+\tfrac12(\mathbf{x}-\mathbf{x}_0)^{\mathsf T}H(\mathbf{x}-\mathbf{x}_0)
$$

where $H$ is the Hessian (matrix of second derivatives $\partial^2U/\partial x_i\partial x_j$ at $\mathbf{x}_0$). Substituting gives

$$
p(\mathbf{x})\propto\exp\!\left(-\tfrac12(\mathbf{x}-\mathbf{x}_0)^{\mathsf T}\,\frac{H}{k_BT}\,(\mathbf{x}-\mathbf{x}_0)\right)
$$

which is a multivariate Gaussian with

$$
\boxed{\Sigma=k_BT\,H^{-1}}
$$

- Stiff directions (large curvature, large Hessian eigenvalue) → small fluctuations.
- Soft modes (small curvature) → large fluctuations.
- The eigenvectors of $H$ (and of Σ) are the **normal modes**.

**Maxwell–Boltzmann velocities** are the simplest case. Kinetic energy is $\tfrac12 m|\mathbf{v}|^2$, so $\Sigma=(k_BT/m)\,I$, where $m$ is the atomic mass and $I$ is the identity matrix. That is an isotropic (spherical) Gaussian with no correlation between $v_x, v_y, v_z$, which connects back to the velocity example in Lesson 1.

---

## Lesson 9: Practice problems

Try these yourself before checking with the sliders or asking for the solution.

### Problem 1

$\boldsymbol\mu=(0,0)$ and

$$
\Sigma=\begin{pmatrix}5&3\\3&5\end{pmatrix}
$$

1. What is the correlation coefficient $\rho$?
2. Find $\det\Sigma$ and $\Sigma^{-1}$.
3. Find the eigenvalues and eigenvectors. What are the semi-axis lengths of the $d_M=1$ ellipse, and which direction is it stretched along?
4. Compute $d_M$ and $p$ at A = (1, 1) and at B = (1, −1).
5. What is the ratio $p(A)/p(B)$? Is it larger or smaller than in the Lesson 7 example, and why?

### Problem 2

Compute the covariance matrix of this data (divide by $N$):

| Obs. | $x_1$ | $x_2$ |
|---|---|---|
| 1 | 0 | 1 |
| 2 | 2 | 1 |
| 3 | 2 | 3 |
| 4 | 4 | 3 |

Then find $\rho$ and $\det\Sigma$. Can this data define a proper 2D Gaussian? Why or why not?

### Problem 3 (conceptual)

A GMM fitted with `covariance_type='diag'` gives a poor fit to a cluster that looks like a tilted cigar in UMAP space. Explain why using the ideas from Lessons 5 and 6, and say which `covariance_type` would fix it.
