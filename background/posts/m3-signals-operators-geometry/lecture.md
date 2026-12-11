# Signals, operators, geometry and imaging

Source: https://xserban.github.io/folia/background/posts/m3-signals-operators-geometry/ · Version 0.1 (2026-12-11) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Han et al. 2024, §5, ¶3], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions.
*Reading time about 25 minutes. The introduction may be added in later versions.*

## Reader’s guide

| Lecture  | Sections   | Pointer                                         |
|----------|------------|-------------------------------------------------|
| pn2      | S1-S3      | band doubling (S1), message passing (S2)        |
| pn3      | S1         |                                                 |
| pn4      | S1, S2, S4 | PhysCARD learns S2’s flux coefficients (pn4 §7) |
| pn5, pn6 | S2, S3     |                                                 |
| fm1      | S1, S3, S4 | octahedral group (S4)                           |
| fm2      | S1, S3, S5 | coil maps, data consistency (S5)                |
| fm3      | S5         | phase wrapping                                  |
| fm4      | S2, S3     | graph diffusion (S2)                            |
| t1       | S5         |                                                 |
| t2       | S1-S3, S5  | Laplacian eigenvectors of LoFNO (t2 §7)         |
| t3       | S5         |                                                 |
| t4       | S2, S4, S5 | meshes as graphs (t4 §5)                        |
| t5, t6   | S4, S5     |                                                 |
| t8       | S5         |                                                 |

## S1. Fourier series, the DFT and aliasing

**In short.** A periodic function is a sum of complex waves $e^{\mathrm i kx}$ whose weights fall faster the smoother the function, and the discrete Fourier transform computes the weights from $N$ equally spaced samples in $O(N\log N)$ operations, turning convolution and differentiation into multiplication. Waves whose wavenumbers differ by a multiple of $N$ give the same samples, so content above $N/2$ is read at a lower wavenumber, which is aliasing.

What can $N$ samples of a periodic function tell us about it, and when do they mislead? The Fourier layers of pn2 and t2, the $k^2$ of pn3, and the k-space of S5 rest on the answer. We work on one period $[0, 2\pi)$. On a period of length $L$, $x$ is replaced by $2\pi x/L$, and mode $k$ makes $k/L$ cycles per unit length, as in S5.

### Fourier series

A periodic $f$ with $\int_0^{2\pi} |f|^2\,dx < \infty$ (the space $L^2$ of M1 S1, here of complex-valued functions) has the Fourier series

$$
f(x) = \sum_{k \in \mathbb Z} \hat f_k\, e^{\mathrm i kx}, \qquad \hat f_k = \frac{1}{2\pi}\int_0^{2\pi} f(x)\, e^{-\mathrm i kx}\, dx ,
$$

which converges to $f$ in mean square: the mean of $|f - \text{partial sum}|^2$ over a period tends to zero (Osgood). Under the inner product $(f, g) = \frac1{2\pi}\int_0^{2\pi} f\,\bar g\,dx$ the waves are orthonormal, since $\frac1{2\pi}\int_0^{2\pi} e^{\mathrm i(k - l)x}\,dx$ is 1 for $k = l$ and 0 otherwise, so $\hat f_k = (f, e^{\mathrm i kx})$ (ours). The integer $k$ is the wavenumber, the number of oscillations per period. When $x$ is time, $k$ counts harmonics, as of the heart rate in pn2. A real $f$ has $\hat f_{-k} = \overline{\hat f_k}$, the complex conjugate, so each pair $\pm k$ adds up to $2\lvert\hat f_k\rvert\cos(kx + \arg\hat f_k)$, with amplitude $2\lvert\hat f_k\rvert$ and phase the angle $\arg\hat f_k$ (ours). Parseval’s identity, $\frac{1}{2\pi}\int_0^{2\pi}|f|^2\,dx = \sum_k |\hat f_k|^2$, adds up the energies of the modes (Osgood).

Data on a window that is not a period are read as their periodic extension. Unequal end values make a jump, with coefficients of order $1/k$ (Osgood) and Gibbs overshoot at the edges, and a wave with a fractional number of periods spreads over every wavenumber (ours). FNO codes pad such a window (pn2). The odd extension of a function on $(0, 1)$ gives M1 S3’s sine series (ours).

### The discrete Fourier transform

Sample $f$ at $x_j = 2\pi j/N$, $j = 0, \dots, N - 1$, with spacing $h = 2\pi/N$, and write $f_j = f(x_j)$. The discrete Fourier transform (DFT) and, for even $N$, its inverse are

$$
\tilde f_k = \frac1N \sum_{j=0}^{N-1} f_j\, e^{-\mathrm i kx_j}, \qquad f_j = \sum_{k=-N/2+1}^{N/2} \tilde f_k\, e^{\mathrm i kx_j} .
$$

For odd $N$ the inverse sums over $|k| \le (N - 1)/2$, with no index $N/2$ (ours). $\tilde f_k$ is the trapezoidal rule (M2 S1) for the integral for $\hat f_k$, with its half-weighted end values merged into one on a whole period, and it repeats with period $N$ in $k$. The inverse holds because $\frac1N\sum_j e^{\mathrm i(k - l)x_j}$ is 1 when $k - l$ is a multiple of $N$ and 0 otherwise. The same identity gives the discrete Parseval identity $\frac1N\sum_j |f_j|^2 = \sum_k |\tilde f_k|^2$ over any $N$ consecutive $k$ (ours). Trefethen weights the sums by $h$ instead of $1/N$, which multiplies $\tilde f_k$ by $2\pi$, and numpy’s `fft` returns $N\tilde f_k$: scalings must be checked before coefficients are compared. Computed directly, the $N$ sums cost $O(N^2)$ operations, and the fast Fourier transform (FFT) computes them in $O(N\log N)$ (Trefethen). Scattered samples need a non-uniform DFT and other fast algorithms (standard background, not read).

Real samples give $\tilde f_{-k} = \overline{\tilde f_k}$ (Trefethen’s conjugation rule), so the coefficients $k = 0, \dots, \lfloor N/2\rfloor$, which FFT routines for real input store, hold all the information. A layer that multiplies mode $k$ by a weight $\lambda_k$ returns a real function for every real input only if $\lambda_{-k} = \overline{\lambda_k}$ (ours), which is why a Fourier neural operator imposes this symmetry on its weights (pn2). With indices modulo $N$, $k = 0$ and, for even $N$, $k = N/2$ are their own partners, so their coefficients and weights must be real (ours).

### Aliasing and the Nyquist wavenumber

At the nodes, $e^{\mathrm i kx}$ and $e^{\mathrm i(k + mN)x}$ agree for every integer $m$, since $e^{\mathrm i mNx_j} = e^{2\pi\mathrm i mj} = 1$. If $f$ is continuous and $\sum_k |\hat f_k| < \infty$, its series converges to $f$ uniformly, and inserting it into the DFT and summing over $j$ first puts into each DFT coefficient all the wavenumbers that share its samples (ours):

$$
\tilde f_k = \sum_{m \in \mathbb Z} \hat f_{k + mN} .
$$

This is aliasing: content at $k + mN$ is read as $k$. For the running example $f(x) = \cos 3x + 0.5\cos 13x$ on $N = 16$ points, $13 = 16 - 3$, so $\hat f_{\mp 13} = 0.25$ folds onto $k = \pm 3$. The DFT gives $\tilde f_{\pm3} = 0.75$ and zero elsewhere, against the true $\hat f_{\pm3} = 0.5$ (ours).

The largest wavenumber the grid holds is the Nyquist wavenumber $N/2$, two samples per wavelength (Trefethen) and half the sampling rate. Since $\sin(Nx_j/2) = 0$ at every node, only its cosine part is seen (ours). A function is band-limited to $K$ if $\hat f_k = 0$ for $|k| > K$. By the aliasing formula, $N \ge 2K + 1$ samples then determine it everywhere, through $\sum_{|k| \le K}\tilde f_k e^{\mathrm i kx}$, and $N = 2K$ samples do not (ours, as Osgood’s finite sampling theorem). M1 S1’s residual $\sin(N\pi x)$, zero at every collocation point $i/N$ but not small, is an alias of zero (ours).

### Convolution, filtering and differentiation

The periodic convolution $(f * g)(x) = \frac1{2\pi}\int_0^{2\pi} f(x - y)\,g(y)\,dy$, a moving weighted sum, has the Fourier coefficients $\hat f_k\hat g_k$ (ours, as Osgood shows for non-periodic functions). Its discrete form is the circular convolution $(f \circledast g)_j = \frac1N\sum_{l=0}^{N-1} f_{j-l}\,g_l$, with indices modulo $N$, so that it wraps around the period. Since $e^{-\mathrm i kx_j} = e^{-\mathrm i kx_l}\,e^{-\mathrm i kx_{j-l}}$ and for each $l$ the sum over $j$ covers a whole period,

$$
\widetilde{(f \circledast g)}_k = \frac1N\sum_{l} g_l\, e^{-\mathrm i kx_l}\;\frac1N\sum_{j} f_{j-l}\, e^{-\mathrm i kx_{j-l}} = \tilde f_k\,\tilde g_k ,
$$

the convolution theorem for the DFT (ours, stated by Trefethen). Multiplication by the circulant matrix with entries $g_{j-l}/N$ (M2 S2) is this convolution, with eigenvalues $\tilde g_k$ (ours). A circular convolution thus costs three FFTs and $N$ products, or two FFTs in a Fourier layer, which stores its weights (pn2, t2). Setting $\tilde f_k = 0$ for $|k| > k_{\max}$ is a low-pass filter, the truncation of a Fourier layer, and the rest of $f$ forms a high band, which fm1 and fm2 treat apart.

Differentiation multiplies $e^{\mathrm i kx}$ by $\mathrm ik$, so a smooth periodic $f$ has $\widehat{(f')}_k = \mathrm ik\hat f_k$ and $\widehat{(f'')}_k = -k^2\hat f_k$ (ours), the $k^2$ of pn3. Spectral differentiation does this on the grid: multiply $\tilde f_k$ by $\mathrm ik$, set the coefficient at $N/2$ to zero for derivatives of odd order, and invert (Trefethen). The zero keeps real data real, since the derivative of $\cos(Nx/2)$ vanishes at the nodes (ours). Even orders keep the mode (Trefethen), and odd $N$ has none. For $f$ band-limited to $K < N/2$ the result is exact up to rounding (ours). The central difference $(f_{j+1} - f_{j-1})/(2h)$ instead multiplies mode $k$ by $\mathrm i\sin(kh)/h$ (ours), close to $\mathrm ik$ only for $kh \ll 1$ and 0.64 times it at $k = N/4$. For $f = \exp(\sin x)$ the largest errors at the nodes are (ours):

| $N$           |      8 |     16 |    32 |
|--------------------|-------:|-------:|------:|
| spectral           | 4.3e-3 | 1.8e-7 | 3e-15 |
| central difference |   0.34 |  0.094 | 0.026 |

The central errors fall by a factor of about 3.6 when $h$ is halved, tending to 4, the order 2 of M2 S1. The spectral errors reach rounding error (M2 S4) at $N = 32$.

### Products and band doubling

Since $e^{\mathrm ik_1x}e^{\mathrm ik_2x} = e^{\mathrm i(k_1 + k_2)x}$, the product of two functions band-limited to $K$ is band-limited to $2K$. A pointwise square, such as the quadratic part of an activation, therefore doubles the band, while tanh, GELU, or ReLU leave no band limit at all, so the counts below hold only for quadratic products (ours). If $2K < N$, the content at $N/2 < |k| \le 2K$ is read at wavenumbers of size $N - |k| \ge N - 2K$. It misses the retained band $|k| \le k_{\max}$ when $N > 2K + k_{\max}$, and nothing folds when $N > 4K$ (ours, as pn2). With $k_{\max} = K$ the condition is $N > 3K$. Truncating both factors to $|k| < N/3$ before multiplying and keeping the same band of the product is the two-thirds rule, and padding the coefficients with zeros to at least $3K + 1$ points, multiplying and truncating back to $|k| \le K$ is the other common remedy (the names are standard background, not read, and the counts ours).

### Smoothness, decay and the Gibbs phenomenon

Integration by parts shows how smoothness sets the decay of $\hat f_k$: a jump in $f$ gives terms of order $1/k$, a corner, where $f'$ jumps, terms of order $1/k^2$, and each further continuous derivative one more power (Osgood, as a rule of thumb). For odd $k$ the square wave $\operatorname{sign}(\sin x)$ has $|\hat f_k| = 2/(\pi|k|)$ and the triangle wave $\pi/2 - |x|$ on $[-\pi, \pi]$ has $2/(\pi k^2)$, and for even $k$ both vanish (ours). For a function that extends to a complex-differentiable function of $x + \mathrm iy$ for $|y| < a$, some $a > 0$, the coefficients decay geometrically, like $e^{-b|k|}$ for every $b < a$ (standard background, not read). For $\exp(\sin x)$, $|\hat f_4| = 2.7 \times 10^{-3}$ and $|\hat f_8| = 1.0 \times 10^{-7}$ (ours). Through the aliasing formula, this decay sets the error of the DFT coefficients, far below the trapezoidal rule’s general order $h^2$, and of the spectral derivatives above.

Partial sums of a discontinuous function overshoot next to the jump, which is the Gibbs phenomenon. For the square wave, $\frac4\pi\sum_{k\ \mathrm{odd},\, k \le 2n-1}\frac{\sin kx}{k}$ with $n = 11$, 51, and 201 terms peaks at 1.17967, 1.17901, and 1.17898, at $x = \pi/(2n)$, approaching $\frac2\pi\operatorname{Si}(\pi) = 1.17898$, where $\operatorname{Si}(y) = \int_0^y \frac{\sin t}{t}\,dt$ (ours). The overshoot, 8.95% of the jump of 2, moves towards the jump but does not shrink, while the mean-square error tends to zero (ours, as Osgood describes). A Fourier layer’s truncation gives nearly such a partial sum, so it rings at sharp fronts (ours), and the interpolant of a sampled jump by band-limited functions rings in the same way (Trefethen), which is why t2 smooths an indicator function before its FFT.

**References for this section.**

- L. N. Trefethen, “Fourier Analysis” and “Fourier Spectral Methods”, chapters 2 and 7 of unpublished lecture notes on finite difference and spectral methods, dated 1994 in the page headers (people.maths.ox.ac.uk/trefethen/2all.pdf and 7all.pdf). Text read for the discrete Fourier transform with its inverse, Parseval’s equality, and the convolution theorem (Theorem 2.9), the conjugation rule (Theorem 2.10), the cost of the FFT, aliasing and the aliasing formula on an unbounded grid, the Nyquist wave number, the overshoot of band-limited interpolation at a jump, spectral differentiation on a periodic grid with the Nyquist coefficient set to zero for derivatives of odd order and kept for even orders, and the decay and discretisation theorems for functions analytic in a strip (Theorems 2.4 and 2.8), stated for the transform on the line. Text read for the formulas.
- B. Osgood, *Lecture Notes for EE 261: The Fourier Transform and its Applications*, Stanford University (see.stanford.edu/materials/lsoftaee261/book-fall-07.pdf, no date printed). Text read for mean-square convergence of Fourier series, Rayleigh’s (Parseval’s) identity, the periodic extension of a function given on one period, the decay of the coefficients with the smoothness of the function as a rule of thumb, with the $1/n$ coefficients of a jump at the end points, the Gibbs phenomenon, the convolution theorem for the Fourier transform, the finite sampling theorem for periodic signals, aliases, and the Nyquist frequency. Its printed limit of the Gibbs peak, 1.089490, is the value for a unit jump, and its 1.09940 for the integral that gives the peak is a misprint for 1.17898.
- Standard background, not read for this lecture: the non-uniform DFT and its fast algorithms, the geometric decay of the Fourier coefficients of a periodic function analytic in a strip, and the names two-thirds rule and zero padding for the remedies against aliasing of products.
- Ours: the complex inner product and the orthonormality of the waves, the amplitude and phase of a real Fourier series, the spreading of a wave with a fractional number of periods and the odd extension, the 1/N scaling of the DFT with its trapezoidal reading (end weights merged), inverse for even and odd $N$, and discrete Parseval identity, the conjugate symmetry of the DFT of real samples, the condition on a real Fourier layer and the self-partnered indices $0$ and $N/2$, the discrete aliasing formula, the running example and the recovery of band-limited functions, the convolution theorems with the derivation for the DFT and the circulant eigenvalues, the spectral and central-difference multipliers, the reason for the Nyquist zero and the derivative table, the band-doubling and dealiasing counts and the activation tails, the coefficients of the square wave, the triangle wave, and $\exp(\sin x)$, the Gibbs numbers, and the ringing of a truncated layer; all checked by script.

## S2. Graph Laplacian, graph diffusion and the discrete maximum principle

**In short.** The graph Laplacian measures how much a function on the nodes of a weighted graph changes across its edges, and its eigenvectors act as Fourier modes, smooth for small eigenvalues and oscillating for large ones. An explicit diffusion step with symmetric weights conserves the total, and with non-negative weights and a time step at most one over the largest degree it creates no new extreme.

### Graphs and the Laplacian

A graph $\mathcal G$ is a set of $N$ nodes and a set of edges, each joining two nodes. Here edges are undirected and carry weights $w_{ij} = w_{ji} \ge 0$, with $w_{ij} = 0$ meaning no edge. A mesh is a graph of vertices and element edges. With the degree $d_i = \sum_j w_{ij}$, the weight matrix $W = (w_{ij})$, and $D = \operatorname{diag}(d_1, \dots, d_N)$, the combinatorial Laplacian is

$$
L = D - W, \qquad (L\mathbf u)_i = \sum_j w_{ij}\,(u_i - u_j), \qquad \mathbf u^{\top} L \mathbf u = \tfrac12 \sum_{i,j} w_{ij}\,(u_i - u_j)^2 .
$$

So $L$ is symmetric and positive semidefinite ($\mathbf u^{\top}L\mathbf u \ge 0$ for every $\mathbf u$). With this sign it corresponds to $-\mathrm d^2/\mathrm dx^2$, as M2’s three-point matrix does. The form vanishes exactly when $\mathbf u$ is constant on every connected component (a largest set of nodes joined by paths of edges), so the multiplicity of the eigenvalue 0 is the number of components (von Luxburg, text read).

On a path of $N$ nodes with unit weights, the interior rows of $L$ are those of M2 S1’s $\mathrm{tridiag}(-1, 2, -1)$, and the end rows have diagonal 1, a zero-flux end in place of M2’s zero value. The eigenvalues are $2 - 2\cos(k\pi/N)$, $k = 0, \dots, N - 1$: the zero and, with $h = 1/N$, $h^2$ times those of M2’s matrix (ours).

### Eigenvectors as Fourier modes

On a ring of $N$ nodes with unit weights, $L$ is circulant, so S1’s discrete Fourier modes $\exp(2\pi\mathrm i jk/N)$ are its eigenvectors, with eigenvalues $2 - 2\cos(2\pi k/N)$ (ours). For $N = 8$ they are 0, 4, and 0.5858, 2, and 3.4142, each twice: mode 0 is constant, mode 4 alternates in sign. On a general graph, the quadratic form of a unit eigenvector of $L$ is its eigenvalue, so eigenvectors with small eigenvalues vary little across heavily weighted edges, and the expansion in these orthonormal eigenvectors is the graph Fourier transform (Shuman et al., text read).

The normalised Laplacians $L_{\mathrm{sym}} = D^{-1/2} L D^{-1/2}$ and $L_{\mathrm{rw}} = D^{-1} L$, which need positive degrees, have the same eigenvalues (von Luxburg, text read). For a connected graph they lie in $[0, 2]$, with 2 attained exactly when the graph is bipartite, its nodes splitting into two sets with every edge running between them (Shuman et al., text read), as the ring of 8 is (ours). Laplacian positional encodings use the eigenvectors of $L_{\mathrm{sym}}$ with the smallest non-zero eigenvalues, each fixed only up to sign (Dwivedi et al., text read) or, for a repeated eigenvalue, only through its eigenspace, as on the ring (ours). LoFNO takes the largest (t2 §7).

On a triangle mesh, weights $w_{ij} = \tfrac12(\cot\gamma + \cot\delta)$, with $\gamma$ and $\delta$ the two angles opposite the edge, give the cotangent Laplacian, a discretisation of the Laplace–Beltrami operator (Bronstein et al., text read). Since $\cot\gamma + \cot\delta = \sin(\gamma + \delta)/(\sin\gamma \sin\delta)$, such a weight is negative when the two angles sum to more than $\pi$ (ours). The matrix stays positive semidefinite (Bronstein et al., text read), but a negative weight breaks the maximum principle below (ours).

### Graph diffusion and conservation

Graph diffusion, $\mathrm d\mathbf u/\mathrm d\tau = -L\mathbf u$, moves each node value towards its neighbours’. An explicit Euler step of size $\Delta\tau$ (M2 S2), with $\alpha_{ij} = \Delta\tau\, w_{ij}$, reads

$$
u_i^{+} = u_i + \sum_j \alpha_{ij}\,(u_j - u_i), \qquad \mathbf u^{+} = (I - \Delta\tau L)\,\mathbf u .
$$

It is one round of message passing with fixed messages (ours). PhysCARD learns the $\alpha_{ij}$ (pn4 §7) and graph networks the messages (t4 §5), so below $\alpha_{ij}$ is any array. Node $i$ gains the flux $F_{ij} = \alpha_{ij}(u_j - u_i)$ from node $j$. If $\alpha_{ij} = \alpha_{ji}$, then $F_{ji} = -F_{ij}$, each flux cancels its partner in $\sum_i \sum_j F_{ij}$, and $\sum_i u_i$ is unchanged, whatever the sign of the $\alpha_{ij}$ (ours).

### The discrete maximum principle

Rearranged, the step is

$$
u_i^{+} = \Bigl(1 - \sum_j \alpha_{ij}\Bigr) u_i + \sum_j \alpha_{ij}\, u_j .
$$

If $\alpha_{ij} \ge 0$ and $\sum_j \alpha_{ij} \le 1$ at every node ($\Delta\tau \max_i d_i \le 1$ when $\alpha_{ij} = \Delta\tau\,w_{ij}$), the coefficients are non-negative and sum to one, so each new value is a convex combination of the old values at the node and its neighbours and lies between their minimum and maximum (ours). This discrete maximum principle needs non-negativity and the bound, not symmetry. Rees states it for the θ-scheme on a grid (text read). For θ = 0 his condition is this one (ours). The implicit step $\mathbf u^{+} = (I + \Delta\tau L)^{-1}\mathbf u$ creates no new extreme for any $\Delta\tau$ if $w_{ij} \ge 0$, through M2 S1’s M-matrix property (ours).

On the ring of 8, from a unit spike at node 0, $\alpha = 0.4$ (node sum 0.8) gives $(0.2, 0.4, 0, \dots, 0, 0.4)$. With $\alpha = 0.6$ (node sum 1.2) it gives $(-0.2, 0.6, 0, \dots, 0, 0.6)$, and one $\alpha_{ij}$ of $-0.1$ among values of 0.4 gives $-0.1$ at the neighbour. All three sum to 1. The last two create a new minimum (ours).

For non-negative weights $\lambda_{\max}(L) \le 2\max_i d_i$, so the bound gives M2 S2’s stability limit $\Delta\tau \le 2/\lambda_{\max}(L)$ (ours). On the ring of 8 both limits are $0.5$, and at $\alpha = 0.6$ mode 4 is multiplied by $-1.4$ per step. The converse fails on a star of one centre and four leaves ($\lambda_{\max} = 5$, $\max_i d_i = 4$): $\Delta\tau = 0.3$ is stable, yet a spike at the centre becomes $-0.2$ (ours).

**References for this section.**

- U. von Luxburg, *A tutorial on spectral clustering*, arXiv:0711.0189 (version 1), 2007. Text read for the weighted graph, degrees, the Laplacian $D - W$, its quadratic form, positive semidefiniteness and null space, and the two normalised Laplacians with their common eigenvalues.
- D. I Shuman, S. K. Narang, P. Frossard, A. Ortega, and P. Vandergheynst, *The emerging field of signal processing on graphs: extending high-dimensional data analysis to networks and other irregular domains*, arXiv:1211.0053 (version 2). Text read for the name combinatorial Laplacian, its orthonormal eigenvectors and their non-uniqueness, the graph Fourier transform, the reading of small and large eigenvalues as low and high frequencies, and the range $[0, 2]$ of the normalised spectrum with its bipartite case.
- V. P. Dwivedi, C. K. Joshi, A. T. Luu, T. Laurent, Y. Bengio, and X. Bresson, *Benchmarking graph neural networks*, arXiv:2003.00982 (version 5). Text read for positional encodings from the normalised Laplacian, their sign ambiguity, and the generic message-passing update.
- M. M. Bronstein, J. Bruna, T. Cohen, and P. Veličković, *Geometric deep learning: grids, groups, graphs, geodesics, and gauges*, arXiv:2104.13478 (version 2). Text read for the cotangent Laplacian of a triangle mesh, its positive semidefiniteness and symmetry, its convergence to the continuous operator, and the Laplace–Beltrami operator. Text read for the formula.
- T. Rees, *NSDE 1: Lecture 16*, course notes, Rutherford Appleton Laboratory (numerical.rl.ac.uk/media/people/tyrone-rees/nsde/notes/Lecture16.pdf). Text read for the discrete maximum principle of the θ-scheme for the two-dimensional heat equation. Text read for the formulas.
- Ours: the sign remark, the path graph’s spectrum against M2’s matrix with its $h^2$ relation, the ring’s Fourier eigenvectors and eigenvalues, the eigenvalue as the quadratic form of a unit eigenvector, the ring of 8 as a bipartite graph, the repeated-eigenvalue ambiguity of positional encodings, the sign of a cotangent weight and the loss of the maximum principle under a negative weight, the message-passing reading of the step, conservation from symmetric coefficients, the convex-combination argument and its step bound, the equivalence with Rees’s explicit condition, the implicit step, the bound $\lambda_{\max}(L) \le 2\max_i d_i$, and the ring and star examples; all checked by script.

## S3. Kernel integral operators and discretisation invariance

**In short.** A neural operator layer integrates its input against a kernel; in practice a sum over the known points replaces the integral, each weighted by the size of its region. With such weights the outputs of fixed parameters settle as the points are refined, which is all that discretisation invariance promises, not equal outputs on two coarse grids or an accurate model.

### Operators and compact sets

An operator maps a function space $\mathcal A$, a vector space of functions with a norm (M1 S1), to a second space $\mathcal U$. The solution operator $G^\dagger$ of a parametric PDE (M1 S6) maps a coefficient, boundary value, or geometry $a$ to the solution $u$. A network $G_\theta$ with parameters $\theta$ is fitted to pairs $(a, G^\dagger(a))$, with $a$ drawn from an input distribution $\mathbb P_a$ (Kovachki, Lanthaler, and Stuart). $G^\dagger$ is continuous if close inputs give close outputs, and Lipschitz if $\lVert G^\dagger(a) - G^\dagger(a') \rVert_{\mathcal U} \le C \lVert a - a' \rVert_{\mathcal A}$ for all $a, a'$, with Lipschitz constant $C$. For a linear operator both mean bounded.

A set of inputs is compact if every sequence in it has a subsequence that converges to an element of the set (standard background, not read). Closed and bounded, enough in $\mathbb R^n$, is not enough in an infinite-dimensional space: the functions $\sin(k\pi y)$, $k = 1, 2, \dots$, on $(0, 1)$ all have $L^2$ norm $1/\sqrt 2$, but any two are at distance 1 (ours), so the set is closed and no subsequence converges.

### The kernel integral operator and its quadrature

For a continuous kernel $\kappa(x, y)$ on $\bar\Omega \times \bar\Omega$, with $\Omega$ a bounded domain, the integral operator

$$
(\mathcal K v)(x) = \int_\Omega \kappa(x, y)\, v(y)\, \mathrm d y ,
$$

is a bounded linear operator on $L^2(\Omega)$ (by the Cauchy–Schwarz inequality, ours). The Nyström discretisation replaces the integral by a quadrature rule with points $y_j$ and weights $w_j$ (Martinsson):

$$
(\mathcal K v)(x) \approx \sum_{j=1}^{N} w_j\, \kappa(x, y_j)\, v(y_j) .
$$

The weights are $1/N$ for uniformly random points in a unit-size domain (Monte Carlo), cell sizes on a mesh, or those of a higher-order rule (Kovachki et al., M2 S1).

Take $\kappa(x, y) = \exp\!\big(-(x - y)^2/(2 \cdot 0.1^2)\big)$, $v(y) = \sin 2\pi y + 1$ on $(0, 1)$, and $x = 0.3$, where $(\mathcal K v)(0.3) = 0.44607368$ (ours). The midpoint rule ($y_j = (j - \tfrac12)/N$, $w_j = 1/N$) has order of convergence 2 here (M2 S1), with error ratios per doubling rising from 3.7 to 4.0. The plain sum ($w_j = 1$) grows like $N$ (ours):

| $N$ | midpoint error | plain sum |
|---------:|---------------:|----------:|
|       16 |         5.9e-5 |      7.14 |
|       64 |         4.1e-6 |      28.5 |
|      256 |         2.6e-7 |     114.2 |

On points crowded towards 0, $y_j = ((j - \tfrac12)/N)^2$, the lengths $w_j = (2j - 1)/N^2$ of the cells $[((j-1)/N)^2, (j/N)^2]$ as weights again give order 2, but with weights $1/N$ the sum converges to 0.4344, not 0.4461, since it counts each region by its number of points.

### The neural operator layer and three kernels

Kovachki et al. build a neural operator from layers

$$
v \mapsto \varphi\big(W v + \mathcal K v + b\big) ,
$$

with a matrix $W$ applied at every point, a constant vector $b$, a pointwise nonlinear activation $\varphi$, and a learned matrix-valued kernel in $\mathcal K$ (pn2 §2). No parameter belongs to a grid. Three kernels recur, each cheaper than the full sum (Kovachki et al.).

- An offset kernel $\kappa(x - y)$ on a periodic box of unit length. On a uniform grid with weights $1/N$ the sums at the grid points form a circular convolution, which S1’s convolution theorem (period $L = 1$) computes with the fast Fourier transform in $O(N \log N)$ operations (ours). The Fourier neural operator learns the kernel’s Fourier coefficients up to $k_{\max}$. Its layer is defined at any points, but the FFT needs a uniform grid (Kovachki et al., S1).
- A kernel restricted to a ball around $x$, summed over neighbours with Nyström weights: the graph neural operator, built as a graph neural network (Kovachki et al., S2).
- A kernel of low rank, $\kappa(x, y) = \sum_{i=1}^{p} \psi_i(x)\, \chi_i(y)$, so that $\mathcal K v = \sum_i \psi_i \int_\Omega \chi_i v$: the form of DeepONet, whose trunk network gives the $\psi_i$ and branch network the coefficients, nonlinear in $v$ (Azizzadenesheli et al., Lu et al.).

### Four meanings of “independent of the grid”

*Discretisation invariance.* Kovachki et al. ask a model with a fixed number of parameters to (i) accept the input at any points, (ii) be evaluable at any output point, and (iii) converge to a continuum operator as the discretisation is refined. They require (iii) for each fixed $\theta$, uniformly over each compact set of inputs, as the points fill the domain, and prove it for their neural operators by Riemann sums, for continuous activations and inputs and outputs continuous on the closed domain, so that point values exist. On the running example the fixed two-layer network $h = \tanh(0.5\,v + \mathcal K v - 0.2)$, output $(\mathcal K h)(0.3)$, settles at 0.19743 with order 2 on uniform and on crowded points (ours). Discretisation invariance is a limit: it says nothing about two finite grids, the rate, or how close $G_\theta$ is to $G^\dagger$.

*Resolution invariance* is (i) and (ii) without (iii), as for sum-aggregating graph networks (Kovachki et al.). With plain sums the two-layer network accepts every grid, but its output grows like $N$, from 4.0 at $N = 16$ to 64.1 at $N = 256$ (ours).

*Representation equivalence* asks for zero aliasing error on band-limited functions: sampling, applying the discrete map, and interpolating (S1) must reproduce the continuous operator exactly on every grid that determines the functions (Bartolucci et al.). An FNO’s Fourier multiplication meets this, but a pointwise activation need not (Bartolucci et al.). For example (ours), two Fourier layers that keep only the modes $|k| \le 3$, unchanged, with a pointwise square between them, map $\cos 3x$ on S1’s period $[0, 2\pi)$ to $\tfrac12$, since the second layer cuts the square’s mode 6 (S1’s band doubling). On 8 points mode 6 folds onto mode 2, which is kept, and the output is $\tfrac12 + \tfrac12 \cos 2x$. From $N = 10$ on it is exact: the outputs converge, but at $N = 8$ the model is not representation equivalent. With tanh, aliasing shrinks with $N$ but is never zero (ours).

*Zero-shot super-resolution*, training on a coarse grid and evaluating on a finer one, is an empirical test on chosen problems, not a property (Kovachki et al., Azizzadenesheli et al.). Kovachki et al.’s errors stop depending on a fine enough resolution but do not vanish.

### Universal approximation for operators

Chen and Chen’s 1995 theorem, as restated by Lu et al. and by Kovachki, Lanthaler, and Stuart, says: for a continuous non-polynomial activation, a continuous operator on a compact set of continuous functions, and any $\varepsilon > 0$, some network of DeepONet’s form, reading the input at finitely many sensor points, is within $\varepsilon$ of the operator, uniformly on the compact set and in the output location. Kovachki et al.’s Theorem 11 gives the analogue for their neural operators, in the norm of $\mathcal U$, for $L^p$, Sobolev, or continuous-function spaces on Lipschitz domains. These are existence results, under no constraint on model size, data, or optimisation (Kovachki, Lanthaler, and Stuart). Of a trained network’s approximation, optimisation, and generalisation errors (Lu et al.), they bound only the first, at an unstated network size and only on the compact set. Rates are in pn2’s Background.

**References for this section.**

- N. Kovachki, Z. Li, B. Liu, K. Azizzadenesheli, K. Bhattacharya, A. Stuart, and A. Anandkumar, *Neural operator: learning maps between function spaces with applications to PDEs*, arXiv:2108.08481 (version 6) (held text). Text read for the three requirements of discretisation invariance and their definitions (discrete refinement, discretised uniform risk, Definition 4), Theorem 8 and its Riemann-sum proof, the layer with its matrix-valued kernel integral and the O(J²) cost of the full sum, Monte Carlo and Riemann-sum quadrature, the Nyström approximation and the ball-restricted kernel of the graph neural operator, the Fourier layer, resolution invariance of graph networks, the transformer as a special case (Section 5.2), DeepONet’s relation (Section 5.1), zero-shot super-resolution and resolution-independent errors, the universal approximation Theorem 11 with Assumptions 9 and 10, and Theorem 13.
- F. Bartolucci, E. de Bézenac, B. Raonić, R. Molinaro, S. Mishra, and R. Alaifari, *Representation equivalent neural operators: a framework for alias-free operator learning*, arXiv:2305.19913 (version 2) (held text). Text read for operator aliasing (Definition 3.1), ReNOs (Definition 3.4) and the frames that represent inputs and outputs, band-limited spaces, the contrast with discretisation invariance, the squared-magnitude example, the FNO’s activation, and ReLU’s unbounded band.
- L. Lu, P. Jin, and G. E. Karniadakis, *DeepONet: learning nonlinear operators for identifying differential equations based on the universal approximation theorem of operators*, arXiv:1910.03193 (version 3), CC BY-NC-SA 4.0 (held text). Text read for Theorem 1 (Chen and Chen’s theorem) and its branch term, the split of the error into approximation, optimisation, and generalisation errors, and the fixed sensors.
- N. B. Kovachki, S. Lanthaler, and A. M. Stuart, *Operator learning: algorithms and analysis*, arXiv:2402.15715 (version 1), CC BY 4.0 (held text). Text read for operator learning as supervised learning on function spaces, Theorem 4.2, what universal approximation does not constrain, the classical universal approximation statement, and its extension to input measures of unbounded support.
- K. Azizzadenesheli, N. Kovachki, Z. Li, M. Liu-Schiaffini, J. Kossaifi, and A. Anandkumar, *Neural operators for accelerating scientific simulations and design*, arXiv:2309.15325 (version 5) (held text). Text read for the quadrature form of the integral layer, lifting and projection, discretisation convergence, zero-shot super-resolution, the separable kernel of DeepONet and the original DeepONet’s fixed input grid, the FFT’s need for a regular grid, and the transformer’s fixed grid.
- P.-G. Martinsson, *M397C Fast algorithms in scientific computing, Lecture 26: Boundary integral equations*, slides, The University of Texas at Austin, 28 April 2022 (users.oden.utexas.edu/~pgm), licence none stated (held text). Text read for the Nyström discretisation with quadrature nodes and weights and the weighting of refined regions. Text read for the formulas (pages 12 and 18).
- Chen and Chen (1995), the universal approximation theorem for operators: not read, cited as restated by Lu et al. and by Kovachki, Lanthaler, and Stuart.
- Standard background, not read for this lecture: compact sets and their characterisation in $\mathbb R^n$ (Heine–Borel), compactness of a continuous image of a closed bounded interval, continuity and Lipschitz continuity of operators, and the compactness of an integral operator with a square-integrable kernel.
- Ours: the distances between the sines and the closedness of their set, the boundedness of the integral operator by Cauchy–Schwarz, the running example (exact value, midpoint errors and ratios, plain sums, crowded points with the cell-length and importance weights, and random points), the equality of the uniform quadrature sum and the FFT product and its exactness for band-limited data, the unit box against S1’s period, the two-layer network with weighted and plain sums and its limit, averaging on crowded points, the grid condition of the Fourier layer, the Fourier-layer example of aliasing and the tanh aliasing, and the reading of what each notion does not claim; all checked by script.

## S4. Symmetry, groups and equivariance

**In short.** A model respects a symmetry when transforming its input, for example rotating a vessel, leaves its output unchanged (invariance) or transforms it alike (equivariance). Equivariance can be built into every layer (exact), learned from transformed data (approximate), or obtained by moving each input to a standard pose (exact where that pose is well defined).

### Groups and group actions

A symmetry group $G$ is a set of transformations with a composition $gg'$ (apply $g'$, then $g$) such that $gg'$ is again in $G$, the identity $e$ is in $G$, each $g$ has an inverse $g^{-1}$ in $G$, and composition is associative (Bronstein et al., text read). The plane’s rotations by 0°, 90°, 180°, and 270° form a group (ours).

The rotations of space, the $3 \times 3$ orthogonal matrices $R$ with $\det R = +1$, form SO(3) (Bronstein et al., text read). The maps $x \mapsto Rx + t$ with a rotation $R$ and a translation $t$ form SE(3). Adding reflections, of determinant $-1$, gives O(3) and E(3) (standard background, not read; Bronstein et al. for E(3), text read).

A group action assigns to each $g$ and object $x$ an object $g \cdot x$, with $e \cdot x = x$ and $g \cdot (g' \cdot x) = (gg') \cdot x$ (Bronstein et al., text read). The *orbit* of $x$ is the set of all $g \cdot x$, and its *stabiliser* the group of all $g$ with $g \cdot x = x$ (Kaba et al., text read). Under the four rotations, the orbit of $(1, 0)$ is $(\pm 1, 0)$ and $(0, \pm 1)$ and its stabiliser $\{e\}$, while the origin is its own orbit, with all four as stabiliser (ours).

### Invariance and equivariance

Let $G$ act on the inputs and outputs of $f$, possibly differently. Then $f$ is invariant if $f(g \cdot x) = f(x)$ and equivariant if $f(g \cdot x) = g \cdot f(x)$ for every $g$ and $x$, the $g$ on the right acting on outputs (Cohen and Welling, Bronstein et al., text read). If $f_1$ and $f_2$ are equivariant and $G$ acts on the outputs of $f_1$ as on the inputs of $f_2$, then $f_2(f_1(g \cdot x)) = f_2(g \cdot f_1(x)) = g \cdot f_2(f_1(x))$, so a stack of such layers is equivariant (ours).

For a vessel mesh $x$, t4 §6 writes $f(Rx + t) = f(x)$ for a scalar output such as the pressure drop, and $f(Rx + t) = R f(x)$ for the wall shear stress vectors. The physical answer obeys them only if everything that sets the flow is part of $x$ and moves with the vessel, inflow and outflow conditions included. At constant density gravity only adds a hydrostatic pressure, symmetric only under rotations about the vertical and translations, which wall shear stress feels only through prescribed outlet pressures (ours).

### How fields transform

For a rotation $R$, the rotated scalar, vector, and second-order tensor fields are $$
s'(x) = s(R^{-1}x), \qquad u'(x) = R\,u(R^{-1}x), \qquad \sigma'(x) = R\,\sigma(R^{-1}x)\,R^{\top},
$$ where $R^{-1}x$ is the point that the rotation carries to $x$ (Cohen and Welling, Bronstein et al., text read for the scalar rule). Continuum mechanics uses the same rules for objective quantities under a change of observer (Abeyaratne, text read). On a mesh the values travel with the nodes, so t4’s rule only turns them, $u_i \mapsto R u_i$. Translations move points, not vectors (ours). The vortex $u(x) = (-x_2, x_1)$ rotated by 90° with the vector rule is the same vortex, while moving only the coordinates gives $(x_1, x_2)$, a source with divergence 2 instead of 0 (ours).

On a periodic square grid a 90° rotation maps nodes to nodes. For a smooth random $32 \times 32$ field, the five-point Laplacian commutes with it to rounding error. A filter on scalars commutes with these rotations exactly when its weights are unchanged by them, as the five-point stencil’s are, so the one-sided difference $s(x_1 + 1, x_2) - s(x_1, x_2)$ does not (ours).

### Translations and the Fourier phase

Shifting a periodic signal by $t$, $s(x) \mapsto s(x - t)$, multiplies its Fourier coefficient $\hat s_k$ by $e^{-\mathrm i k t}$ (ours): $|\hat s_k|$ is invariant and the phase turns. By S1’s convolution theorem, the normalised convolution with a filter $\psi$ multiplies $\hat s_k$ by $\hat\psi_k$, which commutes with the phase factor, so periodic convolution is translation-equivariant (ours; Cohen and Welling, text read).

### Discrete groups of grid models

The group p4 contains the translations by whole cells and the rotations by 90° about grid points, and p4m adds reflections. Both are infinite, but the stabiliser of a grid point has 4 and 8 elements (Cohen and Welling, text read). On a cubic grid the stabiliser, with reflections, is the 48 matrices with one entry $\pm 1$ in each row and column, the full octahedral group that fm1 §5 uses, and 24 of them are rotations (ours).

A group convolution uses one rotated or reflected copy of each filter per stabiliser element, each giving an output channel, and for p4 rotating the input rotates the channels and permutes them cyclically (Cohen and Welling, Bronstein et al., text read; ours, checked). Against a planar layer with as many filters, the first layer costs 4, 8, 24, or 48 times as much and later layers, whose inputs carry these channels, 16 to 2,304 times (Cohen and Welling, text read; ours for the cube).

### Three routes to a symmetric model

*Equivariant layers* are exact, up to rounding, for the transformations built in, and only for those: a p4 network has no guarantee for a 45° rotation (ours). Mesh and point-cloud networks can build in every rotation and translation, for example when learned functions see only distances $|x_i - x_j|$ and other invariants and a vector output at node $i$ is a weighted sum of the differences $x_i - x_j$ (Bronstein et al., text read; ours, checked).

*Augmentation* trains an ordinary network on transformed copies of the data, so the symmetry holds only as far as training achieves it. In a least-squares toy, one random 90° rotation of each training pair leaves the fitted matrix about 1.3% from equivariant with 100 pairs (2.4% without augmentation) and 0.1% with 10,000. All four rotations leave none, as the least-squares fit is unique, while a small tanh network trained on them keeps a small error (ours).

Canonicalisation estimates a transformation $h(x)$ in $G$ from a standard pose to $x$ and sets $\phi(x) = h(x) \cdot f(h(x)^{-1} \cdot x)$ for any network $f$, which is equivariant if $h(g \cdot x) = g\,h(x)$ (Kaba et al., text read). An input with a stabiliser larger than $\{e\}$, such as a circle under rotation, admits no such $h$ and so no unique pose (Kaba et al., text read), and near such inputs the pose is unstable, as noise on a nearly circular ellipse shows (ours).

Gauge-equivariant convolutions on surface meshes use a local frame at each point (t4 §5), and frame indifference of constitutive laws is left to M6.

**References for this section.**

- T. S. Cohen and M. Welling, *Group equivariant convolutional networks*, ICML 2016, arXiv:1602.07576 (version 3). Text read for the definitions of equivariance and invariance, the groups p4 and p4m, the stabiliser of the origin, the action on feature maps, the translation equivariance of convolution and its failure under rotation, the group correlation and its equivariance, and the filter-transformation implementation, with the filter shapes that set the cost of the first and later layers.
- S.-O. Kaba, A. K. Mondal, Y. Zhang, Y. Bengio, and S. Ravanbakhsh, *Equivariance with learned canonicalization functions*, ICML 2023, arXiv:2211.06489 (version 3; CC BY-NC-SA 4.0). Text read for orbits, the stabiliser, the canonicalised form of an equivariant function, the equivariance condition on the canonicalisation function, and the problem of symmetric inputs.
- M. M. Bronstein, J. Bruna, T. Cohen, and P. Veličković, *Geometric deep learning: grids, groups, graphs, geodesics, and gauges*, arXiv:2104.13478 (version 2). Text read for the group axioms, group actions, SO(3), E(3) as rotations, translations, and reflections, invariant and equivariant functions, group convolution, and equivariant message passing on point clouds (text read for the formula, p. 88).
- R. Abeyaratne, *Continuum Mechanics*, vol. II of *Lecture Notes on the Mechanics of Solids*, MIT, 2012 (personal and non-profit instructional use). Text read for the definition of an objective quantity and the transformation of objective scalar, vector, and tensor quantities under a change of observer (section 3.8, book pp. 89-90).
- Ours: the closure example, the orbit and stabiliser examples, equivariance of compositions with matching actions, the gravity remark, the mesh rule against the field rule, the vortex example, the grid test of the Laplacian and the stencil criterion, the Fourier shift rule, translation equivariance through the convolution theorem, the counts 48 and 24, the group-convolution checks and the cost factors for the cube, the mesh-layer check, the augmentation toy and its network check, and the canonicalisation example; all checked by script, except the gravity and 45° remarks, which are arguments.
- Standard background, not read: O(3) and SE(3) as named groups, and the name octahedral group.

## S5. MRI k-space, velocity encoding and image quality

**In short.** An MR scanner records samples of the spatial Fourier transform of the image, so the sampling grid fixes the field of view and the pixel size, and skipping samples regularly folds the image onto itself, S1’s aliasing with image and frequency exchanged. Blood velocity is read from a phase that wraps beyond the encoding velocity, and noise and coarse voxels limit what 4D flow MRI reports.

### k-space and the sampling grid

Magnetic field gradients make the signal phase vary linearly with position, so each received value is one sample of the spatial Fourier transform $M(k) = \int m(x)\,e^{-2\pi\mathrm i kx}\,dx$ of the complex image $m(x)$ (Çukur et al., text read). The samples, indexed by the spatial frequency $k$ in cycles per metre, form k-space. We take one receiver coil, a static image, and Cartesian sampling: $N$ values per axis on the uniform grid $k_\ell = \ell\,\Delta k$ for S1’s wavenumbers $\ell = -N/2+1, \dots, N/2$ ($N$ even).

Sampling $M$ at spacing $\Delta k$ sums copies of the image shifted by multiples of $1/\Delta k$, the field of view, and keeping $N$ samples blurs the sum with a sinc (Çukur et al., text read), S1’s aliasing with $x$ and $k$ exchanged. So $\Delta k$ times the inverse DFT of S1 returns this image on centred nodes $x_j = j\,\Delta x$ if $k_\ell x_j = \ell j/N$, which ties the grids (ours): $$
\mathrm{FOV} = N\Delta x = \frac{1}{\Delta k}, \qquad \Delta x = \frac{\mathrm{FOV}}{N} = \frac{1}{2k_{\max}}, \qquad k_{\max} = \frac{N\Delta k}{2}, \qquad k_\ell = \frac{\ell}{\mathrm{FOV}}.
$$ For FOV = 0.2 m and $N = 64$, $\Delta k = 5$ m⁻¹, $k_{\max} = 160$ m⁻¹, and $\Delta x = 3.125$ mm (ours). An object 0.15 m from the centre appears at −0.05 m (ours).

Resolution is usually quoted as this spacing, though effective resolution can be coarser (Dyverfeldt et al., text read): a point becomes a sinc about 1.2 pixels wide at half maximum (ours).

### Undersampling, coils and data consistency

Scan time grows with the number of k-space lines, and accelerated scans skip lines along one axis (Zbontar et al., text read). Keeping every $R_{\mathrm{acc}}$-th line, for $R_{\mathrm{acc}}$ dividing $N$ and $\ell = 0$ among them, multiplies $\Delta k$ by the acceleration factor $R_{\mathrm{acc}}$, and the zero-filled inverse DFT is the mean of $R_{\mathrm{acc}}$ copies of the image shifted by multiples of $N/R_{\mathrm{acc}}$ pixels (ours): $$
\tilde m_j = \frac{1}{R_{\mathrm{acc}}} \sum_{p=0}^{R_{\mathrm{acc}}-1} m_{j + pN/R_{\mathrm{acc}}}, \qquad \text{indices modulo } N.
$$ At $R_{\mathrm{acc}} = 2$ a box of 24 pixels on $N = 64$ appears twice at half intensity, 32 pixels apart (ours). By S1’s convolution theorem zero-filling convolves the image with the mask’s inverse DFT: $R_{\mathrm{acc}}$ spikes for regular lines, one spike over a noise-like floor for random ones (ours).

Each receiver coil $i$ sees the image weighted pointwise by its coil sensitivity map $S_i(x)$ and records $y_i = P\,\mathcal F(S_i m)$ plus noise, stacked over the coils as the forward operator $\mathcal M m$, with $P$ the sampling mask (Zbontar et al., Çukur et al., text read). With two coils, two pixels $a$ and $b$ folded together at $R_{\mathrm{acc}} = 2$ give two linear equations, solvable without noise when $S_1(a)S_2(b) \ne S_1(b)S_2(a)$, while one coil, or maps in the same ratio at $a$ and $b$, leave them undetermined (ours). Parallel imaging unfolds in image space (SENSE) or fills missing lines in k-space (GRAPPA), and compressed sensing adds a sparsity prior and gains from random sampling (Çukur et al., text read).

Reconstruction is an inverse problem, minimising $\lVert y - \mathcal M m\rVert^2 + \lambda\Psi(m)$ with a prior $\Psi$ (Çukur et al., text read). Unrolled networks alternate, for a fixed number of iterations, a learned denoiser with a data-consistency step (Çukur et al., Aggarwal et al., text read). For one coil of unit sensitivity on a Cartesian grid, with $\hat y$ the network’s k-space and a weight $\lambda_{\mathrm{dc}} \ge 0$, minimising $\lambda_{\mathrm{dc}}|y - z|^2 + |z - \hat y|^2$ per sample gives fm2’s step (ours): $$
z = \frac{\lambda_{\mathrm{dc}}\,y + \hat y}{1 + \lambda_{\mathrm{dc}}} \ \text{at acquired samples}, \qquad z = \hat y \ \text{elsewhere}.
$$ As $\lambda_{\mathrm{dc}} \to \infty$ the acquired samples become the measurements. Aggarwal et al. weight the network term instead and use conjugate gradients for several coils (text read), so with a unitary DFT (not S1’s $1/N$) their $\lambda$ is $1/\lambda_{\mathrm{dc}}$ (ours).

Training pairs undersample fully sampled k-space retrospectively, which flatters a method if that k-space came from zero-padded magnitude images (Shimron et al., text read), a relative of the inverse crime.

### Velocity encoding and phase wrapping

In phase-contrast MRI two acquisitions differ by a velocity-sensitising gradient, and their phase difference $\Delta\phi$ is proportional to the velocity component along it (standard background, not read). The velocity encoding $v_{\mathrm{enc}}$ is the velocity that gives a phase shift of $\pi$ (Dyverfeldt et al., text read), so $v = v_{\mathrm{enc}}\Delta\phi/\pi$. A phase is known only modulo $2\pi$, so a velocity beyond $\pm v_{\mathrm{enc}}$ is read as (ours) $$
v_{\mathrm{read}} = v - 2v_{\mathrm{enc}}\,\mathrm{round}\big(v/(2v_{\mathrm{enc}})\big).
$$ With $v_{\mathrm{enc}} = 1$ m/s, 0.8 m/s reads 0.80, 1.3 reads −0.70, and −1.6 reads 0.40 m/s (ours): phase wrapping. The consensus recommends $v_{\mathrm{enc}}$ slightly above the largest expected velocity, as a higher $v_{\mathrm{enc}}$ lowers the velocity-to-noise ratio (Dyverfeldt et al., text read): at an amplitude signal-to-noise ratio $A/\sigma = 10$ per acquisition, with $\sigma$ the noise standard deviation per real component, the velocity noise is about $\sqrt2\,v_{\mathrm{enc}}\sigma/(\pi A) = 0.045\,v_{\mathrm{enc}}$ (ours, for low noise).

4D flow MRI applies phase contrast in all three directions over a volume, resolved over the cardiac cycle, each frame averaged over many heartbeats (Dyverfeldt et al., text read).

### Noise, decibels and partial volume

A decibel is $10\log_{10}$ of a power ratio, here $A^2/\sigma^2$, so $20\log_{10}(A/\sigma) = 10\log_{10}(A^2/\sigma^2)$, and a decibel value converted with the wrong rule is off by a square: 14, 17, and 20 dB are amplitude ratios 5.0, 7.1, and 10, or power ratios 25, 50, and 100 (ours). 4DFlowNet’s 14 to 17 dB use the power rule (Ferdian et al.), so these are ratios 5.0 to 7.1 of the image’s root-mean-square signal to their noise $\sigma$ (ours).

A voxel reports the mean velocity over its extent (Dyverfeldt et al., text read), so the partial volume effect flattens peaks and wall gradients. Take a parabolic profile on a one-dimensional cut across the vessel, with $n$ box voxels whose outer edges lie on the walls. The first voxel’s value over its centre’s distance from the wall gives $1 - 2/(3n)$ of the true wall gradient, and for even $n$ the highest voxel reads low by $4/(3n^2)$ of the peak (ours). For a 9.6 mm vessel on 2.4 mm voxels ($n = 4$) the peak reads 8.3% low and the gradient 0.83 of the true one, and for a 4.8 mm vessel ($n = 2$) 33% and 0.67 (ours). Five to six voxels across suffice for flow volume (Dyverfeldt et al., text read), yet at $n = 5$ the gradient is still 0.87 of the true one (ours).

**References for this section.**

- T. Çukur, S. U. H. Dar, V. A. Nezhad, Y. Jun, T. H. Kim, S. Fujita, and B. Bilgic, *A tutorial on MRI reconstruction: from modern methods to clinical implications*, arXiv:2507.16715 (version 2), CC BY 4.0. Text read for k-space as the Fourier transform of the image, the field of view $1/\Delta k$, the replicas at period $1/\Delta k$ and the sinc blur of truncated sampling (eqs. 9-10), the imaging operator with sampling pattern and coil sensitivities, the unitary Fourier transform, reconstruction as a regularised inverse problem, SENSE, GRAPPA, and compressed sensing, unrolled networks alternating with data-consistency steps over a fixed number of iterations, and Gaussian k-space noise. Text read for its resolution expression (p. 3), which is not used.
- P. Dyverfeldt et al., *4D flow cardiovascular magnetic resonance consensus statement*, Journal of Cardiovascular Magnetic Resonance 17 (2015), PMC4530492, CC BY 4.0. Text read for the definition of 4D flow MRI, frames averaged over many cardiac cycles, the definition of the velocity encoding, phase wraps, the velocity-to-noise ratio, the recommended encoding velocity, voxels per vessel, quoted against effective resolution, and spatial averaging over a voxel.
- E. Shimron, J. I. Tamir, K. Wang, and M. Lustig, *Implicit data crimes: machine learning bias arising from misuse of public data*, PNAS 119 (2022), doi:10.1073/pnas.2117203119, CC BY 4.0. Text read for retrospective subsampling, the scanner processing pipeline, zero padding and magnitude images (conjugate-symmetric k-space), and the optimistic bias of subsampling processed data.
- J. Zbontar et al., *fastMRI: an open dataset and benchmarks for accelerated MRI*, arXiv:1811.08839 (version 2). Text read for undersampling against resolution, lines omitted only along the phase-encoding direction, aliasing, and the multi-coil measurement model with its entry-wise product.
- H. K. Aggarwal, M. P. Mani, and M. Jacob, *MoDL: model based deep learning architecture for inverse problems*, arXiv:1712.02862 (version 4). Text read for the single-coil Cartesian forward model, the unrolled alternation, and the closed-form and conjugate-gradient data-consistency steps.
- E. Ferdian et al., *4DFlowNet: super-resolution 4D flow MRI using deep learning and computational fluid dynamics*, Frontiers in Physics 8 (2020), doi:10.3389/fphy.2020.00138 (held text), and its preprint arXiv:2004.07035 (version 1). Text read for the velocity encoding and the noise added in k-space. Text read for the SNR formula in the preprint (p. 7): signal power averaged over all samples.
- Ours: the grid relations and the worked example, the factor $\Delta k$ on S1’s inverse DFT, the fold of an object outside the field of view, the width of the point-spread function, the fold-over formula for $R_{\mathrm{acc}}$ dividing $N$ and its controls, the convolution-theorem view of regular and random masks, the two-coil determinant condition, the data-consistency step and its relation to MoDL’s under a unitary DFT, the wrapping formula and examples, the velocity-noise formula with $\sigma$ per real component, the decibel conversions and the root-mean-square reading of 4DFlowNet’s ratios, and the partial-volume formulas and examples. All are checked by script.
- Standard background, not read: the phase-contrast mechanism (a velocity-sensitising gradient and a phase difference proportional to velocity).
