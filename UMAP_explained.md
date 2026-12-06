# UMAP: How It Works, Step by Step

*Uniform Manifold Approximation and Projection, built up from intuition to equations, with one small dataset followed through every step.*

---

## Contents

1. [What UMAP does](#1-what-umap-does)
2. [Notation](#2-notation)
3. [The toy dataset](#3-the-toy-dataset)
4. **Stage A: describing the data as a weighted graph**
   - [Step 1: Nearest neighbours](#step-1-nearest-neighbours)
   - [Step 2: ρ, where "close" starts](#step-2-ρ-where-close-starts)
   - [Step 3: σ and the weights](#step-3-σ-and-the-weights)
   - [Step 4: Making the graph symmetric](#step-4-making-the-graph-symmetric)
5. **Stage B: drawing the graph in low dimensions**
   - [Step 5: Closeness in the picture](#step-5-closeness-in-the-picture)
   - [Step 6: The cost function](#step-6-the-cost-function)
   - [Step 7: Deriving the forces](#step-7-deriving-the-forces)
   - [Step 8: Running the optimisation](#step-8-running-the-optimisation)
6. [Hyperparameters](#6-hyperparameters)
7. [Reading a UMAP plot](#7-reading-a-umap-plot)
8. [UMAP compared with PCA and t-SNE](#8-umap-compared-with-pca-and-t-sne)
9. [Using UMAP for phase identification](#9-using-umap-for-phase-identification)
10. [The whole algorithm on one page](#10-the-whole-algorithm-on-one-page)
11. [References](#11-references)

---

## 1. What UMAP does

### The problem

Each data point is described by many numbers (features). For example, each Cr atom in a simulation can be described by 40 Steinhardt order parameters, so every atom is a point in a 40-dimensional space. We cannot look at 40 dimensions. We want a 2-D or 3-D picture in which points that are similar in the original space sit close together.

### The intuition: a crumpled sheet

Imagine the data lie on a crumpled sheet of paper floating in a large room.

- Two points **next to each other on the sheet** are also close in the room, so their straight-line distance is trustworthy.
- Two points **on different folds** can be close through the air but far apart along the sheet, so their straight-line distance is misleading.

An everyday version: houses on the same street are about as far apart as a straight line says, but two towns on opposite sides of a mountain look close on a map while the road between them is long.

So UMAP trusts **only short distances**, between each point and its nearest neighbours, and builds everything else from those.

### The two stages

UMAP works in two stages:

| Stage | Where | What it produces |
|---|---|---|
| **A** | Original high-dimensional space | A weighted graph: who is close to whom, and how strongly |
| **B** | Low-dimensional picture (2-D or 3-D) | Positions whose own graph matches the Stage A graph as closely as possible |

The full sequence of steps:

| Step | Stage | Question it answers |
|---|---|---|
| 1 | A | Who are each point's nearest neighbours? |
| 2 | A | Where does "close" start for each point? (ρ) |
| 3 | A | How fast does closeness fade for each point? (σ, weights) |
| 4 | A | How do we combine the two one-way opinions of each pair? (symmetric weights) |
| 5 | B | How do we measure closeness in the picture? |
| 6 | B | How do we score how wrong a picture is? (cost) |
| 7 | B | Which way should each point move to reduce the cost? (gradients) |
| 8 | B | How are the moves run in practice? (optimisation) |

---

## 2. Notation

Every symbol used in this document, defined before it appears in any equation:

| Symbol | Meaning |
|---|---|
| $N$ | Number of data points |
| $D$ | Number of features (original dimensions) |
| $\mathbf{x}_i$ | Point $i$ in the original space; $x_{im}$ is its $m$-th feature |
| $k$ | Number of neighbours each point looks at (`n_neighbors`) |
| $d_{ij}$ | Distance between $\mathbf{x}_i$ and $\mathbf{x}_j$ in the original space |
| $\rho_i$ | Distance from point $i$ to its single nearest neighbour |
| $\sigma_i$ | Local length scale ("unit size") of point $i$ |
| $w_{i\to j}$ | One-way weight from $i$ to $j$, between 0 and 1 |
| $W_{ij}$ | Final symmetric weight of the pair $i,j$ |
| $\mathbf{y}_i$ | Position of point $i$ in the low-dimensional picture |
| $\delta_{ij}$ | Distance between $\mathbf{y}_i$ and $\mathbf{y}_j$ in the picture |
| $s$ | Squared picture distance, $s = \delta_{ij}^2$ |
| $v_{ij}$ | Closeness of $i$ and $j$ in the picture, between 0 and 1 |
| $a, b$ | Two constants that set the shape of $v_{ij}$, fitted from `min_dist` |
| $C$ | Cost: how badly the picture matches the data |
| $\alpha$ | Step size (learning rate) during optimisation |

---

## 3. The toy dataset

To keep the arithmetic visible, we follow five points with two features each ($D = 2$) through the whole algorithm. Pretend we cannot see them, exactly as we cannot see 40 dimensions.

| Point | Feature 1 | Feature 2 |
|---|---|---|
| A | 0 | 0 |
| B | 1 | 0 |
| C | 0 | 2 |
| D | 5 | 5 |
| E | 6 | 5 |

We use $k = 3$ neighbours throughout (Step 3 explains why $k = 2$ would not work for this toy).

---

# Stage A: Describing the data as a weighted graph

## Step 1: Nearest neighbours

### The distance formula

The Euclidean distance between points $i$ and $j$ is

$$
d_{ij} = \sqrt{\sum_{m=1}^{D} \left(x_{im} - x_{jm}\right)^2}
$$

In words: subtract feature by feature, square each difference, add them, and take the square root. With 40 order parameters the sum has 40 terms.

**Example, C to D:**

$$
d_{CD} = \sqrt{(0-5)^2 + (2-5)^2} = \sqrt{25 + 9} = \sqrt{34} = 5.831
$$

All pairs, computed the same way:

| | A | B | C | D | E |
|---|---|---|---|---|---|
| **A** | – | 1.000 | 2.000 | 7.071 | 7.810 |
| **B** | 1.000 | – | 2.236 | 6.403 | 7.071 |
| **C** | 2.000 | 2.236 | – | 5.831 | 6.708 |
| **D** | 7.071 | 6.403 | 5.831 | – | 1.000 |
| **E** | 7.810 | 7.071 | 6.708 | 1.000 | – |

### Picking the neighbours

For each point, keep the $k = 3$ smallest distances in its row. Every other distance is discarded from now on.

| Point | 1st neighbour | 2nd neighbour | 3rd neighbour |
|---|---|---|---|
| A | B (1.000) | C (2.000) | D (7.071) |
| B | A (1.000) | C (2.236) | D (6.403) |
| C | A (2.000) | B (2.236) | D (5.831) |
| D | E (1.000) | C (5.831) | B (6.403) |
| E | D (1.000) | C (6.708) | B (7.071) |

### The neighbour relation is not symmetric

A lists D, but D does not list A; E lists both B and C, but neither of them lists E. With $k = 2$ the effect is even clearer: D and E both list C, while C lists only A and B. One point can count another as a neighbour without the favour being returned. Step 4 deals with this.

### Practical notes

- **Speed.** Comparing every pair costs about $N^2$ distance calculations. UMAP uses a fast approximate method (nearest-neighbour descent) that finds almost the same neighbour lists.
- **Scaling.** Every feature counts equally in the distance formula. If one feature ranges from 0 to 100 and another from 0 to 0.1, the first dominates. Standardise every feature to mean 0 and standard deviation 1 before running UMAP.

---

## Step 2: ρ, where "close" starts

### The idea

Points in a dense region have their nearest neighbour very close; points in a sparse region have it far away. If we used raw distances, points in sparse regions would look disconnected from everything.

UMAP lets each point measure distances **starting from its own nearest neighbour**. In a city your nearest house may be 10 m away, on a remote farm 2 km away, yet each person calls that nearest house "next door". "Next door" is relative, not a fixed number of metres.

A thermometer makes the structure clear. To read it you need **where zero is** and **how big one degree is**. UMAP gives every point both settings:

- $\rho_i$ sets the **zero** (this step);
- $\sigma_i$ sets the **size of one unit** (Step 3).

### Definition

$$
\rho_i = \min_{j} \, d_{ij} \quad \text{(distance to the nearest neighbour)}
$$

UMAP then works with the **shifted distance** $d_{ij} - \rho_i$. The nearest neighbour always has shifted distance 0, and every other neighbour is measured as "how much farther than my nearest one".

### On the toy data

| Point | $\rho$ | Shifted distances to its 3 neighbours |
|---|---|---|
| A | 1.000 | 0, 1.000, 6.071 |
| B | 1.000 | 0, 1.236, 5.403 |
| C | 2.000 | 0, 0.236, 3.831 |
| D | 1.000 | 0, 4.831, 5.403 |
| E | 1.000 | 0, 5.708, 6.071 |

C has the largest $\rho$ because it sits a little apart from A and B. After shifting, its first two neighbours are almost equally near (0 and 0.236). D and E still see their other neighbours as far away, because $\rho$ fixes only the zero; the unit size is still the same for everyone. That is the job of $\sigma$.

### Why this matters: local connectivity

Because every point's nearest neighbour sits at shifted distance 0, **every point is guaranteed at least one full-strength connection**. No point floats off on its own.

This has a side effect worth knowing. Add an outlier F at (20, 20). Its distances are 20.518 to E, 21.213 to D and 26.907 to C, so $\rho_F = 20.518$ and its shifted distances are 0, 0.695 and 6.389. Although F is far from everything, it gets a full-strength link to E. In the final picture F is pulled next to the D–E group and looks like an ordinary member. **Outliers are hidden in a UMAP plot**; detect them from the raw distances (for example a large $\rho$) instead.

---

## Step 3: σ and the weights

### The idea

After the shift, D still sees C as 4.831 beyond its nearest neighbour, while A sees C as only 1.000 beyond. Each point needs its own unit size: a point in a sparse region should use a large unit, so that its far-away neighbours still count; a point in a dense region should use a small one.

UMAP achieves this with a **fixed budget**: every point gets the same total amount of "closeness" to share among its $k$ neighbours, and each point chooses the unit size that makes its own total hit that budget exactly.

### Two functions used here

- **The exponential** $e^{-x}$ (with $e \approx 2.718$) turns a distance into a closeness score. At $x = 0$ it equals 1 (fully close); as $x$ grows it falls smoothly towards 0.
- **The base-2 logarithm** $\log_2 k$ is the power to which 2 must be raised to give $k$. For example $\log_2 3 = 1.585$ because $2^{1.585} \approx 3$. This is the budget.

### The rule

The one-way weight from point $i$ to its neighbour $j$ is

$$
w_{i\to j} = \exp\!\left(-\,\frac{\max\left(0,\; d_{ij} - \rho_i\right)}{\sigma_i}\right)
$$

and $\sigma_i$ is chosen so that the weights of $i$'s $k$ neighbours add up to the budget:

$$
\sum_{j=1}^{k} w_{i\to j} = \log_2 k
$$

The nearest neighbour always gets $e^0 = 1$; the remaining neighbours share what is left of the budget. Points that are not among $i$'s $k$ neighbours get weight 0.

### Why $k = 2$ fails for the toy

With $k = 2$ the budget is $\log_2 2 = 1$, which the nearest neighbour already uses up on its own, leaving nothing for the second neighbour ($\sigma \to 0$). With $k = 3$ the budget is $1.585$, leaving $0.585$ to share.

### Finding σ: a one-dimensional search

There is no closed-form formula for $\sigma_i$, so UMAP searches for it (binary search). For point A, with shifted distances 0, 1.000 and 6.071, we need

$$
1 + e^{-1.000/\sigma} + e^{-6.071/\sigma} = 1.585
$$

| Trial $\sigma$ | to B | to C | to D | Sum | Verdict |
|---|---|---|---|---|---|
| 1.0 | 1 | 0.368 | 0.002 | 1.370 | too small → increase $\sigma$ |
| 2.0 | 1 | 0.607 | 0.048 | 1.655 | too large → decrease $\sigma$ |
| 1.5 | 1 | 0.513 | 0.017 | 1.531 | too small |
| … | | | | | keep halving the interval |
| **1.706** | **1** | **0.556** | **0.028** | **1.585** | ✓ |

One entry in full: for $\sigma = 2.0$ and neighbour C, $e^{-1.000/2.0} = e^{-0.5} = 0.607$.

### All five points

| Point | Shifted distances | $\sigma$ | Weights |
|---|---|---|---|
| A | 0, 1.000, 6.071 | 1.706 | 1, 0.556, 0.028 |
| B | 0, 1.236, 5.403 | 1.919 | 1, 0.525, 0.060 |
| C | 0, 0.236, 3.831 | 0.440 | 1, 0.585, 0.000 |
| D | 0, 4.831, 5.403 | 4.154 | 1, 0.313, 0.272 |
| E | 0, 5.708, 6.071 | 4.788 | 1, 0.304, 0.281 |

What the numbers show:

- **D's unit is about 9 times larger than C's** (4.154 against 0.440). D lives in a sparse neighbourhood, so it stretches its unit, and C at distance 5.831 still receives weight 0.313.
- **C's unit is tiny** because its first two neighbours are almost equally near; its third neighbour D gets essentially zero weight.
- **Every row sums to 1.585.** Every point carries the same total closeness, whether its region is dense or sparse.

Check for D: $e^{-4.831/4.154} + e^{-5.403/4.154} = 0.313 + 0.272$, and $1 + 0.313 + 0.272 = 1.585$ ✓.

### Two general properties

- **Scale does not matter locally.** If every distance in the data were doubled, every $\rho$ and every $\sigma$ would double and the weights would stay exactly the same. UMAP cares only about distances relative to each point's own ruler.
- **Density information is deliberately removed.** Because every neighbourhood is normalised to the same budget, a tight cluster and a loose cluster look alike to the rest of the algorithm. This is why the size of a cluster in a UMAP plot says nothing about its spread in the original space.
- **Larger $k$ means a larger budget.** For $k = 15$ the budget is $\log_2 15 \approx 3.9$, so $\sigma$ grows and more neighbours receive sizeable weights: each point "reaches" further.

---

## Step 4: Making the graph symmetric

### The problem

The weights of Step 3 are one-way opinions, and they often disagree:

- $w_{D\to C} = 0.313$ ("C is fairly close to me");
- $w_{C\to D} = 0.000$ ("D is not close at all").

Both are reasonable from each point's own view, because D uses a large unit and C a tiny one. But the final picture has a single distance between C and D, so each pair needs a single weight.

### Reading weights as probabilities

Treat each weight as the probability that the connection is real, estimated independently by each of the two points. UMAP asks: **what is the probability that at least one of them says "connected"?**

An analogy: two friends might call you tonight, with probabilities 0.5 and 0.6. The probability that at least one calls is one minus the probability that neither calls:

$$
1 - (1-0.5)(1-0.6) = 1 - 0.2 = 0.8
$$

### The rule (fuzzy union)

$$
W_{ij} = w_{i\to j} + w_{j\to i} - w_{i\to j}\, w_{j\to i}
$$

This is the same expression multiplied out. A missing direction (when $j$ is not in $i$'s neighbour list) counts as 0.

**Example, B and C:**

$$
W_{BC} = 0.525 + 0.585 - (0.525)(0.585) = 1.110 - 0.307 = 0.803
$$

### Why the union and not an average or a maximum

| Method | B–C | C–D |
|---|---|---|
| Average | 0.555 | 0.157 |
| Maximum | 0.585 | 0.313 |
| **Fuzzy union** | **0.803** | **0.313** |

- When **both points agree** (B–C), the union is larger than either opinion: two independent "yes" votes reinforce each other. For example, two weights of 0.9 combine to $0.9 + 0.9 - 0.81 = 0.99$.
- When **only one point speaks** (C–D), the union keeps that opinion intact instead of halving it.
- If either weight is 1, the result is always 1: $1 + w - 1\cdot w = 1$.

The opposite choice, the product $w_{i\to j}\,w_{j\to i}$ ("both must agree"), would delete every one-sided link. In the toy, the two groups would become almost completely disconnected and the picture could place them anywhere relative to each other. (The `umap-learn` setting `set_op_mix_ratio` blends between union and product; its default, 1.0, is the pure union.)

### All pairs in the toy

| Pair | $w_{i\to j}$ | $w_{j\to i}$ | $W_{ij}$ | Meaning |
|---|---|---|---|---|
| A–B | 1 | 1 | **1.000** | certain neighbours |
| D–E | 1 | 1 | **1.000** | certain neighbours |
| A–C | 0.556 | 1 | **1.000** | C is certain, so the pair is certain |
| B–C | 0.525 | 0.585 | **0.803** | both fairly sure, so strong |
| B–D | 0.060 | 0.272 | **0.316** | weak link |
| C–D | 0.000 | 0.313 | **0.313** | weak, one-sided |
| C–E | 0 | 0.304 | **0.304** | weak, one-sided |
| B–E | 0 | 0.281 | **0.281** | weak, one-sided |
| A–D | 0.028 | 0 | **0.028** | almost nothing |
| A–E | 0 | 0 | **0** | no edge |

### End of Stage A

This table is the complete description of the data that UMAP carries forward:

- **Group 1 (A, B, C)** is held together by weights of 0.8 to 1.0.
- **Group 2 (D, E)** is held together by a weight of 1.0.
- **Between the groups** there are only weak, mostly one-sided links of about 0.3. They exist because $k = 3$ forced D and E to name three neighbours while their own group has only two members. In general, **if $k$ exceeds the size of a real group, that group is forced to link to outsiders**, which is one way `n_neighbors` changes the final picture.

From here on UMAP never looks at the original features or distances again. Everything that follows uses only the weights $W_{ij}$.

---

# Stage B: Drawing the graph in low dimensions

The plan for Stage B is a loop:

1. **Start**: place every point somewhere in the picture.
2. **Measure**: compute the picture distance $\delta_{ij}$ and closeness $v_{ij}$ of pairs (Step 5).
3. **Score**: compare every $v_{ij}$ with its target $W_{ij}$ and combine the mismatches into one number, the cost (Step 6).
4. **Move**: shift each point slightly in the direction that lowers the cost (Steps 7 and 8).
5. **Repeat** a few hundred times. The final positions are the UMAP plot.

## Step 5: Closeness in the picture

### One ruler for everyone

Each point $i$ has a position $\mathbf{y}_i$ in the picture (unknown at first). The picture distance is the ordinary straight-line distance $\delta_{ij} = \lVert \mathbf{y}_i - \mathbf{y}_j \rVert$, and we need a closeness $v_{ij}$ on the same 0-to-1 scale as $W_{ij}$.

In Stage A every point had its own $\rho$ and $\sigma$. In the picture there is **one shared curve for all points**, because a map has one scale. All the point-specific information is already stored in $W$; the picture's task is to display it with a single scale.

### Why a fast-falling curve in high dimensions but a heavy-tailed curve in the picture

The two curves have different jobs, so they need different shapes.

**In high dimensions the job is to decide who is a neighbour.** This needs a strict curve that falls quickly: the exponential of Step 3. There are two reasons.

1. *Only short distances are trustworthy* (Section 1). A fast-falling curve gives real weight to the closest few points and sends everything else to about zero.
2. *In many dimensions, all distances look alike.* With 40 features, the nearest and farthest neighbours of a point often differ by only a small fraction. Suppose a point's three neighbours are at 10.0, 10.5 and 11.0. A slowly falling curve applied to the raw distances cannot tell them apart:

| Neighbour | $d$ | $1/(1+d^2)$ |
|---|---|---|
| 1st | 10.0 | 0.0099 |
| 2nd | 10.5 | 0.0090 |
| 3rd | 11.0 | 0.0082 |

UMAP's exponential first subtracts $\rho = 10.0$, leaving 0, 0.5 and 1.0, then divides by $\sigma$ (here 0.567):

| Neighbour | $d - \rho$ | $e^{-(d-\rho)/\sigma}$ |
|---|---|---|
| 1st | 0 | 1.000 |
| 2nd | 0.5 | 0.414 |
| 3rd | 1.0 | 0.171 |

The shift removes the large shared part of the distance and the exponential magnifies the small differences that remain, producing a clear ranking.

**In the picture the job is to draw those neighbours on a page that is too small for them.** This needs a forgiving curve that falls slowly: a heavy tail. The reason is the **crowding problem**: low-dimensional space has far less room.

- *Room at equal distance.* The number of points that can all touch one central point without overlapping is 6 in 2-D, 12 in 3-D and 196,560 in 24-D. In 40-D a point can have hundreds of neighbours at almost the same distance; in 2-D only 6 fit, and the rest must be pushed further out.
- *Where neighbours sit.* Of all points within a radius $r$, the fraction lying in the outer shell between $0.9r$ and $r$ is $1 - 0.9^D$. In 2-D this is $1 - 0.81 = 19\%$; in 40-D it is $1 - 0.015 = 98.5\%$. Almost all 40-D neighbours sit at nearly the same distance, and squeezing them into 2-D forces many of them farther out than they "should" be.

The shape of the curve decides what happens to such a pushed-out neighbour. Take a moderately close pair with target closeness 0.3, forced by crowding to sit at $\delta = 2.0$:

| Curve | Ideal $\delta$ for $v = 0.3$ | $v$ at $\delta = 2.0$ | Result |
|---|---|---|---|
| Fast-falling, $e^{-\delta^2}$ | 1.10 | 0.018 | 16 times too small: the picture says "not neighbours at all" |
| Heavy-tailed, $1/(1+\delta^2)$ | 1.53 | 0.200 | close to 0.3: still "fairly close" |

With a fast-falling curve in the picture, every crowded-out neighbour would look like a broken link, the optimiser would drag everything towards the centre, and the clusters would collapse into one blob. With a heavy tail, being pushed out costs little, so the layout has room. The deliberate mismatch between the two curves has a useful side effect: points that are truly unrelated ($W \approx 0$) can reach $v \approx 0$ only by moving far away, which produces **tight clusters separated by clear gaps**. t-SNE uses the same pairing (a Gaussian in high dimensions, a heavy-tailed curve in the picture) for the same reason; van der Maaten and Hinton introduced it in 2008 to fix crowding.

The difference between the curves in numbers:

| $\delta$ | $1/(1+\delta^2)$ | $e^{-\delta^2}$ |
|---|---|---|
| 0 | 1.000 | 1.000 |
| 1 | 0.500 | 0.368 |
| 2 | 0.200 | 0.018 |
| 3 | 0.100 | 0.0001 |

At $\delta = 3$ the heavy-tailed curve is still about 1000 times larger.

### UMAP's curve

$$
v_{ij} = \frac{1}{1 + a\, \delta_{ij}^{\,2b}}
$$

With $a = b = 1$ this is exactly the curve $1/(1+\delta^2)$ above. The constants bend it:

- $a$ stretches the curve sideways;
- $b$ controls how sharply it bends.

You do not choose $a$ and $b$ directly. You choose **`min_dist`**, the distance below which points still count as fully close, and UMAP fits $a$ and $b$ so that $v \approx 1$ up to about `min_dist` and decays beyond it:

| `min_dist` | $a$ | $b$ |
|---|---|---|
| 0.0 | 1.933 | 0.790 |
| 0.1 (default) | 1.577 | 0.895 |
| 0.8 | 0.232 | 1.681 |

**One value in full** (default, $\delta = 2$):

$$
\delta^{2b} = 2^{1.790} = 3.458, \qquad a\,\delta^{2b} = 1.577 \times 3.458 = 5.454, \qquad v = \frac{1}{1 + 5.454} = 0.155
$$

At $\delta = 1$ it is simpler, since 1 raised to any power is 1: $v = 1/(1 + 1.577) = 0.388$.

| $\delta$ | 0 | 0.1 | 0.5 | 1 | 2 | 3 |
|---|---|---|---|---|---|---|
| $v$ (default) | 1.000 | 0.975 | 0.687 | 0.388 | 0.155 | 0.082 |

### Ideal picture distances for the toy

For each pair, the picture distance at which $v_{ij}$ would equal $W_{ij}$ follows from rearranging the curve:

$$
\delta_{ij}^{\text{ideal}} = \left(\frac{1/W_{ij} - 1}{a}\right)^{1/(2b)}
$$

| Pair | Target $W$ | Ideal $\delta$ |
|---|---|---|
| A–B, D–E, A–C | 1.000 | 0 (on top of each other) |
| B–C | 0.803 | 0.354 |
| B–D | 0.316 | 1.194 |
| C–D | 0.313 | 1.203 |
| C–E | 0.304 | 1.232 |
| B–E | 0.281 | 1.310 |
| A–D | 0.028 | 5.624 |
| A–E | 0 | infinitely far |

These cannot all be satisfied at once. A and B should coincide, yet B–D should be 1.194 while A–D should be 5.624. So we need a way to score how wrong a picture is and choose the least-wrong one.

---

## Step 6: The cost function

### Two kinds of mistake

For each pair we have two numbers on the same scale: $W$ (what the data says) and $v$ (what the picture says). A picture can be wrong in two ways:

- **Mistake 1:** real neighbours drawn too far apart ($v < W$).
- **Mistake 2:** strangers drawn too close together ($v > W$).

### The formula

Using the natural logarithm $\ln$ (with $\ln 1 = 0$, $\ln$ of a number above 1 positive, and $\ln$ of a number near 0 large and negative), the cost of one pair is

$$
C_{ij} = \underbrace{W_{ij} \ln\frac{W_{ij}}{v_{ij}}}_{\text{attraction term}} \;+\; \underbrace{(1-W_{ij}) \ln\frac{1-W_{ij}}{1-v_{ij}}}_{\text{repulsion term}}
$$

and the total cost is the sum over all pairs:

$$
C = \sum_{i<j} C_{ij}
$$

This measure is called the **cross-entropy** between the two graphs.

- The **attraction term** is weighted by $W$, so it matters only for real neighbours. It becomes large when $v$ is much smaller than $W$ (Mistake 1); reducing it pulls the pair together.
- The **repulsion term** is weighted by $1 - W$, so it matters only for pairs that are not certain neighbours. It becomes large when $v$ is much larger than $W$ (Mistake 2); reducing it pushes the pair apart.
- When $v = W$ both ratios equal 1, both logarithms are 0, and the pair costs nothing. (When $W = 0$ or $W = 1$, the term multiplied by zero is taken as 0.)

### Worked numbers (default $a = 1.577$, $b = 0.895$)

**B–C ($W = 0.803$) drawn at different distances:**

| $\delta$ | $v$ | Attraction term | Repulsion term | Cost | Effect |
|---|---|---|---|---|---|
| 5.0 | 0.034 | 2.531 | −0.313 | **2.218** | much too far: strong pull |
| 2.0 | 0.155 | 1.321 | −0.287 | **1.034** | too far: pull |
| 0.354 | 0.803 | 0 | 0 | **0** | perfect |
| 0.1 | 0.975 | −0.156 | 0.407 | **0.251** | slightly too close: gentle push |

The $\delta = 2.0$ row in full:

$$
0.803 \ln\frac{0.803}{0.155} = 0.803 \times 1.645 = 1.321, \qquad 0.197 \ln\frac{0.197}{0.845} = 0.197 \times (-1.456) = -0.287
$$

$$
C_{BC} = 1.321 - 0.287 = 1.034
$$

Because B–C is not a certain pair ($W < 1$), drawing the two points on top of each other is also a small mistake.

**A–E ($W = 0$, strangers):** only repulsion remains, $C = -\ln(1 - v)$.

| $\delta$ | $v$ | Cost |
|---|---|---|
| 0.5 | 0.687 | **1.161** (strong push) |
| 3.0 | 0.082 | **0.085** (almost nothing) |

The heavy tail means $v$ never reaches exactly 0 at any finite distance, so the cost of a stranger pair reaches 0 only at infinite separation. In practice the push becomes negligible beyond $\delta \approx 3$ (Step 8 shows the numbers).

**A–B ($W = 1$, certain neighbours):** only attraction remains, $C = -\ln v$.

| $\delta$ | $v$ | Cost |
|---|---|---|
| 0.5 | 0.687 | 0.376 |
| 0.1 | 0.975 | 0.025 |

**C–D ($W = 0.313$) at $\delta = 1.0$ ($v = 0.388$):**

$$
0.313 \ln\frac{0.313}{0.388} = -0.067, \qquad 0.687 \ln\frac{0.687}{0.612} = +0.079, \qquad C_{CD} = 0.012
$$

The repulsion term is larger because $v > W$, so C and D are pushed slightly apart.

### Why not the squared error $(W - v)^2$?

For B–C at $\delta = 5.0$ the squared error is $(0.803 - 0.034)^2 = 0.591$, and it can never exceed 1 however far apart the points are. Cross-entropy gives 2.218 and keeps growing as $v \to 0$, because $\ln(W/v)$ has no upper limit. **Losing a true neighbour is punished very hard**, which is why UMAP preserves local neighbourhoods well.

---

## Step 7: Deriving the forces

To lower the cost we need, for each point, the direction in which the cost decreases fastest. That is the negative of the gradient $\partial C / \partial \mathbf{y}_i$.

### Setup

In 2-D, $\mathbf{y}_i = (y_{i1},\, y_{i2})$. We work with the squared distance

$$
s = \delta_{ij}^2 = (y_{i1}-y_{j1})^2 + (y_{i2}-y_{j2})^2
$$

and write the closeness in terms of $s$ (since $\delta^{2b} = (\delta^2)^b = s^b$):

$$
v = \frac{1}{1 + a\,s^{b}}
$$

Gradient descent moves each point a small step against the gradient:

$$
\mathbf{y}_i \;\leftarrow\; \mathbf{y}_i - \alpha\,\frac{\partial C}{\partial \mathbf{y}_i}
$$

### Simplifying the cost

Expanding the logarithms of the pair cost:

$$
C = \underbrace{W\ln W + (1-W)\ln(1-W)}_{\text{depends only on } W\text{: constant}} \;\underbrace{-\,W\ln v}_{C_{\text{attract}}} \;\underbrace{-\,(1-W)\ln(1-v)}_{C_{\text{repel}}}
$$

$W$ is fixed by the data, so the first part has zero derivative. Only $C_{\text{attract}}$ and $C_{\text{repel}}$ matter.

### The chain rule

$C$ depends on $\mathbf{y}_i$ only through the chain $\mathbf{y}_i \to s \to v \to C$, so

$$
\frac{\partial C}{\partial \mathbf{y}_i} = \frac{dC}{dv}\cdot\frac{dv}{ds}\cdot\frac{\partial s}{\partial \mathbf{y}_i}
$$

The last two factors are shared by attraction and repulsion.

**Factor 1: how $s$ changes when $\mathbf{y}_i$ moves.** Differentiating each coordinate, $\partial s/\partial y_{i1} = 2(y_{i1}-y_{j1})$ and likewise for the second, so

$$
\frac{\partial s}{\partial \mathbf{y}_i} = 2\,(\mathbf{y}_i - \mathbf{y}_j)
$$

This vector lies along the line joining the two points. **Every move therefore happens along that line**; only its size and sign remain to be found.

**Factor 2: how $v$ changes when $s$ changes.** Writing $v = (1 + a s^b)^{-1}$:

$$
\frac{dv}{ds} = -(1 + a s^{b})^{-2}\cdot a\,b\,s^{\,b-1} = -\,\frac{a\,b\,s^{\,b-1}}{(1 + a s^{b})^{2}}
$$

It is negative, as expected: closeness falls as the points separate.

### Attraction: $C_{\text{attract}} = -W \ln v$

Using $1/v = 1 + a s^b$:

$$
\frac{dC_{\text{attract}}}{dv} = -\frac{W}{v} = -W(1 + a s^{b})
$$

Multiplying by factor 2, one power of $(1 + a s^b)$ cancels and the two minus signs cancel:

$$
\frac{dC_{\text{attract}}}{ds} = W\,\frac{a\,b\,s^{\,b-1}}{1 + a s^{b}}
$$

Multiplying by factor 1:

$$
\frac{\partial C_{\text{attract}}}{\partial \mathbf{y}_i} = W \cdot \underbrace{\frac{2\,a\,b\,s^{\,b-1}}{1 + a s^{b}}}_{c_{\text{attract}}} \,(\mathbf{y}_i - \mathbf{y}_j)
$$

The gradient-descent update is

$$
\mathbf{y}_i \leftarrow \mathbf{y}_i - \alpha\, W\, c_{\text{attract}}\,(\mathbf{y}_i - \mathbf{y}_j)
$$

Since $c_{\text{attract}} > 0$, subtracting a positive multiple of $(\mathbf{y}_i - \mathbf{y}_j)$ moves $\mathbf{y}_i$ **towards** $\mathbf{y}_j$: a pull.

### Repulsion: $C_{\text{repel}} = -(1 - W)\ln(1 - v)$

First,

$$
1 - v = \frac{a s^{b}}{1 + a s^{b}} \quad\Longrightarrow\quad \frac{1}{1 - v} = \frac{1 + a s^{b}}{a s^{b}}
$$

The derivative of $-\ln(1 - v)$ is $+1/(1 - v)$, so

$$
\frac{dC_{\text{repel}}}{dv} = (1 - W)\,\frac{1 + a s^{b}}{a s^{b}}
$$

Multiplying by factor 2, $a$ cancels, one $(1 + a s^b)$ cancels and $s^{b-1}/s^b = 1/s$:

$$
\frac{dC_{\text{repel}}}{ds} = -(1 - W)\,\frac{b}{s\,(1 + a s^{b})}
$$

Multiplying by factor 1:

$$
\frac{\partial C_{\text{repel}}}{\partial \mathbf{y}_i} = -(1 - W)\cdot\underbrace{\frac{2\,b}{s\,(1 + a s^{b})}}_{c_{\text{repel}}}\,(\mathbf{y}_i - \mathbf{y}_j)
$$

The update subtracts a negative quantity, i.e. adds:

$$
\mathbf{y}_i \leftarrow \mathbf{y}_i + \alpha\,(1 - W)\, c_{\text{repel}}\,(\mathbf{y}_i - \mathbf{y}_j)
$$

This moves $\mathbf{y}_i$ **away from** $\mathbf{y}_j$: a push.

### The other point of the pair

$s$ depends on $\mathbf{y}_i - \mathbf{y}_j$, so exchanging the roles of $i$ and $j$ flips the sign:

$$
\frac{\partial C}{\partial \mathbf{y}_j} = -\frac{\partial C}{\partial \mathbf{y}_i}
$$

Point $j$ makes the equal and opposite move, like the two ends of a spring.

### Checks

**Numerical check** (default constants, $s = 4$, i.e. $\delta = 2$):

$$
c_{\text{attract}} = \frac{2(1.577)(0.895)\,(4)^{-0.105}}{1 + 1.577\,(4)^{0.895}} = \frac{2.823 \times 0.865}{1 + 1.577 \times 3.458} = \frac{2.441}{6.454} = 0.378
$$

**Limit check.** With $a = b = 1$ (the t-SNE curve $v = 1/(1+s)$):

$$
c_{\text{attract}} = \frac{2}{1 + s}, \qquad c_{\text{repel}} = \frac{2}{s\,(1 + s)}
$$

Repulsion carries an extra factor $1/s$, which is why it is **strong at short range and fades quickly**. For large $s$, $c_{\text{repel}}$ falls roughly like $1/s^{1+b}$.

### Strength of the forces at different distances

Step length of one move (coefficient times separation, with $\alpha = 1$):

| $\delta$ | $c_{\text{attract}}$ | $c_{\text{repel}}$ | Push distance |
|---|---|---|---|
| 0.5 | 2.242 | 4.898 | 2.449 |
| 1.0 | 1.095 | 0.694 | 0.694 |
| 2.0 | 0.378 | – | – |
| 3.0 | 0.183 | 0.016 | 0.049 |

Strangers already about 3 units apart are essentially left alone.

---

## Step 8: Running the optimisation

### From exact gradients to what UMAP actually computes

The exact gradients contain the factors $W$ and $1 - W$, and the total cost has about $N^2/2$ pairs (50 million for 10,000 atoms). UMAP replaces both factors with **sampling**:

| Exact mathematics | What UMAP does instead | Why it is equivalent on average |
|---|---|---|
| Multiply each pull by $W$ | Use edge $(i,j)$ about once every $1/W$ epochs, with no $W$ in the step | Average pull over many epochs = $W$ × one step |
| Multiply each push by $1 - W$, over all pairs | For each edge used, push $i$ away from 5 **random** points | A random point is almost never one of $i$'s $k$ neighbours, so $W \approx 0$ and $1 - W \approx 1$ |

Two safety changes are made in the code:

$$
c_{\text{repel}} = \frac{2\,b}{(0.001 + s)\,(1 + a s^{b})}
$$

The 0.001 prevents division by zero when two points coincide, and every component of every move is **clipped** to the range $[-4, 4]$.

### The starting layout

UMAP does not start from random positions. It builds a first layout from the weight table $W$ in which strongly connected points already sit near each other (a **spectral layout**). Intuitively, treat the edges as springs and find the smoothest ways the whole network can vibrate; points tied by strong springs move together and so receive similar coordinates. These patterns, rescaled, give the starting $\mathbf{y}_i$. The large-scale arrangement of groups is mostly set by this start.

### One edge update

For an edge $(i, j)$ chosen in the current epoch:

**1. Separation and squared distance, from the current positions:**

$$
\mathbf{d} = \mathbf{y}_i - \mathbf{y}_j, \qquad s = \lVert \mathbf{d} \rVert^{2}
$$

**2. Attraction, moving both points:**

$$
\mathbf{g} = \operatorname{clip}\!\left(-\,c_{\text{attract}}(s)\,\mathbf{d}\right), \qquad \mathbf{y}_i \leftarrow \mathbf{y}_i + \alpha\,\mathbf{g}, \qquad \mathbf{y}_j \leftarrow \mathbf{y}_j - \alpha\,\mathbf{g}
$$

**3. Repulsion, for each of 5 random points $k$, moving only $i$:**

$$
\mathbf{d}_k = \mathbf{y}_i - \mathbf{y}_k, \qquad s_k = \lVert \mathbf{d}_k \rVert^{2}, \qquad \mathbf{g}_k = \operatorname{clip}\!\left(c_{\text{repel}}(s_k)\,\mathbf{d}_k\right), \qquad \mathbf{y}_i \leftarrow \mathbf{y}_i + \alpha\,\mathbf{g}_k
$$

The random point is not moved. It is usually a genuine member of some other cluster, and pushing it would disturb that cluster for no reason.

### Worked example (epoch 0, so $\alpha = 1$)

Start with $\mathbf{y}_A = (0, 0)$, $\mathbf{y}_B = (2, 0)$ and $\mathbf{y}_E = (0.756, 1.0)$.

**Attraction on edge A–B** ($W = 1$):

$$
\mathbf{d} = (-2,\,0), \qquad s = 4, \qquad c_{\text{attract}} = 0.378
$$

$$
\mathbf{g} = -0.378 \times (-2,\,0) = (0.756,\,0) \quad (\text{within } [-4, 4]\text{, no clipping})
$$

$$
\mathbf{y}_A = (0.756,\,0), \qquad \mathbf{y}_B = (2,\,0) - (0.756,\,0) = (1.244,\,0)
$$

| | Before | After one step |
|---|---|---|
| Distance $\delta_{AB}$ | 2.000 | 0.487 |
| $v_{AB}$ | 0.155 | 0.697 |
| Cost of the pair | 1.865 | 0.361 |

**Repulsion, with E drawn as one of A's random points** (using A's new position):

$$
\mathbf{d}_E = (0.756,\,0) - (0.756,\,1.0) = (0,\,-1), \qquad s_E = 1
$$

$$
c_{\text{repel}} = \frac{2(0.895)}{(0.001 + 1)(1 + 1.577)} = \frac{1.790}{2.580} = 0.694
$$

$$
\mathbf{g}_E = 0.694 \times (0,\,-1) = (0,\,-0.694), \qquad \mathbf{y}_A = (0.756,\,-0.694)
$$

A has moved towards B and away from E; E has not moved.

**Why clipping matters.** If a random point sat at $\delta = 0.1$ from A ($s = 0.01$), then $c_{\text{repel}} = 158.7$ and the move would be $158.7 \times 0.1 = 15.9$, clipped to 4. Without the cap, one accidental near-collision would throw A across the picture.

### Epochs

**Which edges are used.** Each edge is used about once every $1/W$ epochs, so strong edges pull often and weak ones rarely:

| Edge | $W$ | Used about every … epochs |
|---|---|---|
| A–B | 1.000 | 1 |
| B–C | 0.803 | 1.25 |
| C–D | 0.313 | 3.2 |
| A–D | 0.028 | 36 |

**Step size.** The step size decreases linearly over the run:

$$
\alpha_e = \alpha_0\left(1 - \frac{e}{n_{\text{epochs}}}\right), \qquad \alpha_0 = 1
$$

| Epoch $e$ (of 200) | 0 | 50 | 100 | 150 | 199 |
|---|---|---|---|---|---|
| $\alpha_e$ | 1.00 | 0.75 | 0.50 | 0.25 | 0.005 |

Early epochs make large moves that settle the overall layout; late epochs make small moves that refine it without undoing it. A shrinking step also prevents points from overshooting each other: at short distances the attraction step can be longer than the gap itself when $\alpha = 1$.

**Updates are applied immediately.** UMAP does not compute all moves first and apply them together. Each move changes the positions at once and the next move uses the new positions (stochastic gradient descent), as in the worked example where the push from E used A's position after the pull from B.

**Stopping.** UMAP runs a fixed number of epochs, 200 for large datasets and 500 for small ones (under 10,000 points), with no convergence test. The final $\mathbf{y}_i$ are the plot.

**Cost per epoch.** For 10,000 points with $k = 15$: about 150,000 edge pulls plus 750,000 random pushes, roughly 0.9 million updates, compared with 50 million pairs for the exact cost. This is why UMAP scales to millions of points.

### The loop as code

```python
for e in range(n_epochs):
    alpha = 1.0 - e / n_epochs                     # step size for this epoch

    for (i, j, W_ij) in edges:
        if not due_this_epoch(i, j, W_ij, e):      # edge used about every 1/W epochs
            continue

        # attraction: move both points
        d = y[i] - y[j]
        s = d @ d                                  # squared distance
        if s > 0:
            c_att = 2*a*b * s**(b - 1) / (1 + a * s**b)
            g = np.clip(-c_att * d, -4, 4)
            y[i] += alpha * g
            y[j] -= alpha * g

        # repulsion (negative sampling): move only i
        for _ in range(5):
            k = rng.integers(N)                    # random point
            d = y[i] - y[k]
            s = d @ d
            c_rep = 2*b / ((0.001 + s) * (1 + a * s**b))
            g = np.clip(c_rep * d, -4, 4)
            y[i] += alpha * g
```

Here `y` is an $N \times 2$ array of positions, `rng` is a NumPy random generator, and `due_this_epoch` is the bookkeeping that makes an edge of weight $W$ fire about once every $1/W$ epochs.

---

## 6. Hyperparameters

Each setting acts on a specific part of the algorithm.

| Setting (umap-learn) | Default | Acts on | Effect |
|---|---|---|---|
| `n_neighbors` ($k$) | 15 | Stage A: Steps 1 and 3 | How far each point reaches; small $k$ emphasises fine local detail, large $k$ the large-scale arrangement |
| `min_dist` | 0.1 | Stage B: $a$, $b$ in Step 5 | How tightly points may pack in the picture; does not change who is a neighbour |
| `n_components` | 2 | Stage B | Dimension of the picture; 2–3 to look at, more (e.g. 5–10) as input to clustering |
| `metric` | Euclidean | Step 1 | How $d_{ij}$ is computed |
| `n_epochs` | 200 or 500 | Step 8 | Number of optimisation rounds |
| `negative_sample_rate` | 5 | Step 8 | Random pushes per edge used |
| `set_op_mix_ratio` | 1.0 | Step 4 | Union (1.0) versus product (0.0) of one-way weights |
| `random_state` | none | Steps 1 and 8 | Fixes the random choices so the run is reproducible (in umap-learn this also turns off parallel optimisation, so it is slower) |

### `n_neighbors`

$k$ enters only Stage A. It sets how many edges each point has and therefore how far one point's influence reaches.

- **Small $k$ (for example 5):** each point sees a tiny neighbourhood; real clusters often break into fragments.
- **Default $k = 15$:** compact groups with some internal structure.
- **Large $k$ (for example 50–100):** smoother clusters; the relative arrangement of the groups is more faithful, fine detail is lost. If $k$ exceeds the size of a real group, the group is forced to link to outsiders (as D and E did in the toy).

### `min_dist`

`min_dist` enters only Stage B, through $a$ and $b$. The weight table $W$ is identical for every value, so `min_dist` changes the look of clusters but not which points are neighbours.

- **0.0:** tight clumps; best when the embedding will be fed to a clustering algorithm.
- **0.1 (default):** a balance for visual inspection.
- **0.5–0.8:** points spread evenly inside clusters; topology is kept, fine structure is blurred.

### An illustration

On 539 handwritten digits (3, 5 and 8; 64 features each), a 2-D PCA projection keeps on average about 25% of each point's 15 nearest neighbours, and the three digits overlap heavily. A 2-D UMAP embedding with default settings keeps about 50% and shows three separate groups.

---

## 7. Reading a UMAP plot

| You can trust | You cannot trust |
|---|---|
| **Who is next to whom.** Local neighbourhoods are exactly what the cost protects. | **Cluster size.** $\sigma_i$ normalises density away, so a tight blob is not necessarily a tight cluster in the original space. |
| **Well-separated groups**, provided they persist across several random seeds and a range of $k$. | **Gaps between clusters.** Distances between groups are only loosely constrained. |
| **Continuous paths.** A smooth trail usually reflects a real gradual change. | **The axes.** They have no units or meaning; the picture can rotate or flip between runs. |
| | **Outliers.** Local connectivity attaches every outlier to some group (Step 2). |
| | **A single run.** The optimisation is random; repeat with several seeds. |

---

## 8. UMAP compared with PCA and t-SNE

| | PCA | t-SNE | UMAP |
|---|---|---|---|
| Type | Linear projection | Non-linear, graph-based | Non-linear, graph-based |
| High-dimensional similarity | None (uses covariance) | Gaussian, width from perplexity, normalised over all pairs | $\exp(-(d - \rho)/\sigma)$ over $k$ neighbours, not normalised |
| Picture similarity | – | $1/(1+\delta^2)$ | $1/(1 + a\delta^{2b})$ |
| Objective | Maximise retained variance | KL divergence (attraction only; repulsion comes from normalisation) | Cross-entropy (explicit attraction and repulsion) |
| Cost per iteration | One eigen-decomposition | About $N \log N$ (Barnes–Hut) | About $N \cdot k$ (negative sampling) |
| Embedding new points | Yes | Not in the standard method | Yes (`.transform`) |
| Output dimensions | Any | Usually 2–3 | Any |
| Same result every run | Yes | No (set a seed) | No (set `random_state`) |

On the common claim that UMAP preserves global structure better than t-SNE: Kobak and Linderman (2021) showed that most of the difference comes from the starting layout. t-SNE initialised from PCA preserves global structure about as well as UMAP.

---

## 9. Using UMAP for phase identification

A typical unsupervised workflow for classifying local atomic environments:

1. **Features.** Compute the order parameters for every atom (for example 40 Steinhardt parameters in the Q, W, LQ and LW families).
2. **Standardise.** Scale each parameter to mean 0 and standard deviation 1 so that no family dominates the distances.
3. **Embed.** Run UMAP with a larger `n_neighbors` (about 30), `min_dist = 0.0`, and `n_components` between 3 and 10.
4. **Cluster.** Apply a clustering method to the embedding, such as HDBSCAN or a Gaussian mixture model.
5. **Validate.** Check that the clusters are stable across random seeds and settings, compare them with any known labels or a supervised classifier, and inspect them physically (for example by colouring the trajectory by cluster in OVITO).

**Caution with a Gaussian mixture on a UMAP embedding.** UMAP does not preserve density or cluster shape, so clusters in the embedding are not Gaussian by construction. Choose the number of components with a criterion such as BIC, confirm it is stable across seeds, and check each cluster physically (coordination, local structure) before calling it a phase. The umap-learn documentation recommends a density-based method such as HDBSCAN for this use and warns that an embedding can show apparent clusters in pure noise.

---

## 10. The whole algorithm on one page

**Stage A: the graph**

1. Find the $k$ nearest neighbours of every point using $d_{ij}$.
2. $\rho_i = \min_j d_{ij}$.
3. Find $\sigma_i$ such that $\displaystyle\sum_{j=1}^{k} \exp\!\left(-\frac{\max(0,\, d_{ij} - \rho_i)}{\sigma_i}\right) = \log_2 k$, and set $w_{i\to j} = \exp\!\left(-\dfrac{\max(0,\, d_{ij} - \rho_i)}{\sigma_i}\right)$.
4. $W_{ij} = w_{i\to j} + w_{j\to i} - w_{i\to j}\,w_{j\to i}$.

**Stage B: the picture**

5. Fit $a$, $b$ from `min_dist`; closeness in the picture is $v_{ij} = \dfrac{1}{1 + a\,\delta_{ij}^{2b}}$.
6. Cost: $C = \displaystyle\sum_{i<j}\left[W_{ij}\ln\frac{W_{ij}}{v_{ij}} + (1 - W_{ij})\ln\frac{1 - W_{ij}}{1 - v_{ij}}\right]$.
7. Forces, with $s = \lVert \mathbf{y}_i - \mathbf{y}_j \rVert^2$:
$$
c_{\text{attract}} = \frac{2\,a\,b\,s^{\,b-1}}{1 + a s^{b}}, \qquad c_{\text{repel}} = \frac{2\,b}{(0.001 + s)(1 + a s^{b})}
$$
8. Start from a spectral layout. For $n_{\text{epochs}}$ epochs with $\alpha$ decreasing linearly from 1 to 0: for each edge due this epoch (about every $1/W_{ij}$ epochs), pull $i$ and $j$ together, then push $i$ away from 5 random points, clipping each move to $[-4, 4]$.

The final positions $\mathbf{y}_i$ are the UMAP embedding.

---

## 11. References

- L. McInnes, J. Healy and J. Melville, *UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction*, arXiv:1802.03426 (2018).
- L. van der Maaten and G. Hinton, *Visualizing Data using t-SNE*, Journal of Machine Learning Research 9, 2579–2605 (2008).
- D. Kobak and G. C. Linderman, *Initialization is critical for preserving global data structure in both t-SNE and UMAP*, Nature Biotechnology 39, 156–157 (2021).
- umap-learn documentation, including the sections on parameters and on using UMAP for clustering.
