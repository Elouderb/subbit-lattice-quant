# From Frobenius normal form to geometric compression of pretrained models

**Research handoff for nu-lm · 28 December 2026**

**Objective.** Given a frozen pretrained model, find short, executable expressions for its learned operators. Preserve behavior on unseen inputs while trading storage against inference cost. Begin with post-training fitting. Report any later fine-tuning separately.

**Central hypothesis.** Some layers may reuse geometric transformations that are cheaper to describe than dense weights or independent low-rank factors. A strong test is whether a geometric core makes the remaining error cheaper to encode than spending the same bytes on conventional compression. No model results are claimed here.

## 1. Frobenius decomposition and the cost of coordinates

Use column vectors, $y=Wx$, with $W\in\mathbb R^{m\times n}$. For $m=n$, rational canonical form gives

$$
W=PFP^{-1},\qquad F=\bigoplus_i C(p_i),\qquad p_i\mid p_{i+1}.
$$

For a monic polynomial $p(t)=t^d+\sum_{j=0}^{d-1}a_jt^j$, let $S$ shift each basis vector to the next and send the last to zero. Then

$$
C(p)=S-ae_d^\top,\qquad C(p)x=Sx-a x_d.
$$

A block needs $d$ coefficients and linear work. It is invertible exactly when $a_0\ne0$. In the basis $1,t,\ldots,t^{d-1}$ this is multiplication by $t$ modulo $p$. The larger family $q(C(p))$ multiplies by a learned $q$ modulo $p$. Count the cost of polynomial evaluation separately from storage.

A cyclic vector $v$ produces the Krylov basis $P=[v,Wv,\ldots,W^{n-1}v]$. The first closing relation $W^nv=-\sum_j a_jW^jv$ supplies the feedback coefficients. Multiple cyclic summands handle noncyclic operators. This suggests a connection to nu-lm trajectory tracking. Successive nonlinear layers do not generally iterate a single $W$, so validate any inferred recurrence on fresh trajectories.

**Where compression must come from.** A dense $P$ still costs $n^2$ scalars. Even when its inverse is derived, applying it may require an expensive solve. Full rank alone says little about approximation quality.

### Equivalent bases and recursion

For invertible $Z$ commuting with $F$, replacing $P$ by $PZ$ preserves $W$. For one cyclic block, $Z=q(F)$ with $\deg q<n$ and $\gcd(q,p)=1$. Search this family for a well-conditioned basis that quantizes well or admits a short factorization. A cyclic block gives only $n$ continuous parameters in this search.

One exact recursion substitutes $P_1=P_2F_2P_2^{-1}$ into $W=P_1F_1P_1^{-1}$, giving

$$
W=P_2F_2P_2^{-1}F_1P_2F_2^{-1}P_2^{-1}.
$$

Each level retains a dense terminal basis and adds work. Continue only if the terminal basis becomes measurably cheaper to store and apply. Restrict exact canonical-form experiments to small examples. For floating-point weights, monitor $\kappa_2(P)$, solve residuals and reconstruction after quantization. Use orthogonal Hessenberg or real Schur reduction as numerical controls. Neither reduction guarantees compression.

A practical relaxation fits $W\approx BFB^{-1}+R$ directly with a cheap invertible $B$, such as a short sequence of rotations or alternating invertible diagonals and normalized Hadamard transforms. Constrain diagonal magnitudes away from zero. With an orthogonal $B$, test the representational limitation derived in §6.

## 2. Additive extraction and residual coding

Start with $R_0=W$. At step $k$ choose a cheap operator $A_k$ and subtract its best scalar multiple. Let calibration columns be $X$, with $\Sigma=XX^\top/N$. Define

$$
\langle A,B\rangle_\Sigma=\operatorname{tr}(A\Sigma B^\top),\qquad
\|A\|_\Sigma^2=\|AX\|_F^2/N.
$$

For positive denominator,

$$
\alpha_k=\frac{\langle R_k,A_k\rangle_\Sigma}{\|A_k\|_\Sigma^2},
\quad R_{k+1}=R_k-\alpha_k A_k,\quad
\|R_{k+1}\|_\Sigma^2=\|R_k\|_\Sigma^2-
\frac{\langle R_k,A_k\rangle_\Sigma^2}{\|A_k\|_\Sigma^2}.
$$

This is matching pursuit. Use $\Sigma=I$ for weight reconstruction. A singular empirical second moment ignores unobserved directions. Mix in a small identity penalty or report the unweighted error alongside it. Compute inner products from outputs without forming $\Sigma$.

The decrease holds on fitting data in exact arithmetic. Score the decoded, quantized candidate again before accepting it. Optionally refit all scalar coefficients by least squares. Compare gain per additional serialized byte under a latency ceiling.

Residual choices include sparse outliers with indices, diagonal corrections, $UV^\top$, LittleBit-style binary factors with scales, or another structured term. A progressive decoder can stop at any stored prefix if each prefix is evaluated independently.

**Useful oracle.** For a fixed core $G$ and positive definite $\Sigma=LL^\top$, the optimal unrestricted rank-$r$ correction under this loss is

$$
\Delta_r=[(W-G)L]_rL^{-1},
$$

where brackets denote truncated SVD. This follows by changing variables to $\Delta L$, which preserves rank. Use triangular solves. With ridge regularization this optimizes the regularized objective. The discarded squared singular values give the exact fitting loss before quantization. Compare $G=0$ and $G\ne0$ at ranks affordable after paying for each core.

## 3. Sums, products and shared dictionaries

Unrestricted $\sum_i U_iV_i^\top$ concatenates into one factorization of rank at most $\sum_i r_i$. Likewise, a free middle factor in $A_iF_iB_i$ can be absorbed into a dense neighbor. Useful differences arise through sharing, fixed transforms, mixed precision, sparse routing or different execution costs.

Explore

$$
\widehat W=\sum_{i=1}^K\alpha_i
\prod_{j=1}^{L_i}(F_{ij}+U_{ij}V_{ij}^\top)+S_{\rm sparse}.
$$

Apply rightmost factors first. A product of sums has many expanded paths but shares their parameters. For square factors, telescoping gives

$$
\operatorname{rank}\left(\prod_j(F_j+U_jV_j^\top)-\prod_j F_j\right)
\le\sum_j r_j.
$$

Replace one factor at a time to prove the bound. In particular, identity bases leave a low-rank departure from identity. The base product must earn its cost.

For compatible layers fit $W_\ell\approx UC_\ell V^\top$. Charge shared dictionaries once and constrain each $C_\ell$ to be sparse, block structured or cheap polynomial arithmetic. If using a shared similarity basis with one same-size companion per layer, every pairwise difference has rank at most one because only the last column changes. With $b$ aligned blocks the bound becomes $b$. Inspect difference spectra before investing in this family.

### Displacement rank as a parallel route

Seek cheap generators $A,B$ such that $AW-WB=GH^\top$ has low rank. This accommodates rectangular $W$ with $A$ of size $m$ and $B$ of size $n$. Try shifts, clock/phase operators, companion blocks and sparse generators. When $A=B$ this is a commutator. The identity $WP-PF=0$ motivates the search but retaining $W$ defeats compression.

Reject trivial choices such as $A=B=I$. Disjoint spectra ensure unique Sylvester reconstruction, though conditioning can still be poor. For nonunique recovery encode the nullspace component. Require a fast application algorithm before claiming inference savings.

## 4. Recovering geometric primitives

For square real weights, polar decomposition gives $W=QS$ with orthogonal $Q$ and positive semidefinite $S=VDV^\top$. For invertible weights, normalize the diagonal of a QR triangular factor to obtain $W=QDH$ with unit upper triangular $H$. These provide different descriptions of the same map. Neither identifies a unique semantic operation.

| Primitive | Action or parameterization | What to charge |
|---|---|---|
| Givens rotation | Rotate coordinate pair $(i,j)$ by $\theta$ | Angle and pair indices unless schedule is fixed |
| Householder reflection | $x-2v(v^\top x)/(v^\top v)$ | Nonzero vector and any support metadata |
| Scaling | $Dx$ | Diagonal coefficients and scales |
| Shear | $x+u(v^\top x)$ with $v^\top u=0$ | Two vectors or a coordinate pair and coefficient |
| Permutation | Reorder coordinates | Index map or deterministic rule |
| Companion | Shift plus feedback | Coefficients and block boundaries |
| Weyl or quaternion blocks | Structured phase, shift or coupled rotations | Real storage, layout and conversion costs |

For shear $N=uv^\top$, $N^2=0$, so $e^{tN}=I+tN$ and $(I+N)^{-1}=I-N$. In two dimensions $E_{12}-E_{21}$ generates rotations and $[E_{12},E_{21}]=\operatorname{diag}(1,-1)$ generates relative scaling. Lie closure motivates short products. It does not bound their length or precision cost.

More generally decompose a generator $A=\Omega+\sigma I+E$ into skew, scalar and symmetric traceless parts. Fit products of cheap exponentials with optional reflections for negative determinant. Singular maps need a singular factor or approximation. Noncommuting parts cannot simply be exponentiated separately without error. Avoid generic dense matrix exponentials in the decoder.

## 5. From individual weights to transformer behavior

For rectangular layers use $G=Q_{\rm out}D_{m\times n}Q_{\rm in}^\top$ with a rectangular diagonal or block core and independently structured orthogonal factors. Include FFN up and down projections from the start.

With column inputs, a head's unrotated score operator is $W_Q^\top W_K$. The change $W_Q\mapsto PW_Q$, $W_K\mapsto P^{-\top}W_K$ preserves scores. With RoPE, require $P^\top R_s^\top R_tP^{-\top}=R_s^\top R_t$ for all relevant positions. Account for biases, normalization and shared KV heads. Test actual logits before treating a change as exact.

For values, $W_V\mapsto PW_V$ and the corresponding output slice $W_O\mapsto W_OP^{-1}$ preserve $W_OW_V$ when the intervening aggregation commutes with the channel change. Apply consistent changes across shared heads.

For $f(x)=W_2\phi(W_1x)$ probe $J_f(x)=W_2\operatorname{diag}(\phi'(W_1x))W_1$. For gated FFNs differentiate both branches using Jacobian-vector products. Compare local actions across tokens and contexts. Test proposed geometric interpretations with interventions and held-out behavior.

## 6. First experiment and decision criteria

**Start with a falsifiable constraint.** For a single companion block, $C^\top C-I$ has rank at most two because the first $n-1$ columns are orthonormal. Orthogonal similarity preserves this property. Thus $G=sQCQ^\top$ has at least $n-2$ singular values equal to $|s|$ for $n\ge2$. For $b$ blocks with a global scale the exception count is at most $2b$.

For a rank-$r$ correction, the Gram matrix changes by rank at most $2r$ since the change has column space contained in the span of $G^\top U$ and $V$. Consequently at most $2b+2r$ singular values can depart from the common scale. This gives a cheap rejection test. For sorted singular values of $W$, sum the squared deviations from their mean over the tightest contiguous window of $n-2b-2r$ values when positive. By the singular-value perturbation inequality this lower-bounds squared Frobenius error. It does not bound held-out behavior directly. Independent diagonal scaling or a nonorthogonal basis changes the test.

### Pilot protocol

1. Select a small accessible frozen decoder. Record checkpoint revision, dtype, tokenizer, hardware and seed. Sample early, middle and late attention and FFN matrices. Use disjoint calibration, selection and final evaluation documents.
2. Verify exact identities on tiny synthetic examples in float64. Include known sparse rotations, shear products, a companion core with planted residual, and random matrices with matched singular spectra. Check forward action, inverse where defined, and serialization round trips.
3. Apply the spectral screen above. Compare three cores on eligible weights. Use a scaled orthogonal companion, a fixed schedule of disjoint Givens pairs with learned angles on either side of a learned diagonal, and a diagonal-only control. Sweep 1, 2, 4 and 8 rotation stages per side. Alternate pairings across stages so coordinates can mix.
4. Fit core parameters on calibration outputs with the original model frozen. For each byte budget, spend the remainder on the weighted SVD correction from §2. Quantize, serialize, reload and rerun. Compare against weighted SVD alone, ordinary truncated SVD and groupwise weight quantization at matched bytes. Add binary residuals after establishing the floating-point baseline.
5. Replace one layer at a time, then stack the strongest candidates and recalibrate downstream activations. Measure relative weight error, held-out relative output error, teacher-to-compressed next-token KL, perplexity change, peak memory, prefill throughput and batch-one decode latency. Report warm-up and timing variance.
6. Plot error against actual bits per original weight and latency. Advance a family when it improves the held-out tradeoff over a baseline across several layers. If only random controls improve equally, avoid attributing the result to learned geometry. If dense reconstruction is required, label it storage-only compression.

### Budget accounting example

For $4096^2$ weights, FP16 takes 32 MiB. At 0.5 bits per weight the total allowance is 1 MiB. A hypothetical five-vector FP16 core costs 40 KiB. Each FP16 residual rank costs 16 KiB, leaving room for 61 ranks before metadata, versus 64 without the core. The first comparison is therefore **core plus rank 61 versus rank 64 alone**. Recompute with actual serialized sizes including indices, padding, scales and shared metadata.

### Return to the next researcher

Deliver a reproducible fitting script, a decoder that can apply factors directly, identity tests, per-layer measurements and a short recommendation. Separate proof, empirical observation and conjecture. Report failed families and conditioning problems. If the pilot succeeds, investigate shared dictionaries, simultaneous head reparameterization and nu-lm generator families one at a time.

## References and prior work

- [Rational canonical form](https://mathworld.wolfram.com/RationalCanonicalForm.html) covers the invariant-factor foundation.
- [LittleBit](https://arxiv.org/abs/2506.13771) motivates binary latent factors with learned compensation.
- [SVD-LLM](https://arxiv.org/abs/2403.07378) motivates the activation-weighted baseline and sequential correction.
- [Learning Compressed Transforms with Low Displacement Rank](https://arxiv.org/abs/1810.02309) develops structured generators and low-rank displacement.

The proposed experiments combine these ideas for post-training compression. Establish novelty separately before making publication claims.
