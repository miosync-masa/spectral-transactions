# Exact five-party tensor recovery by asymmetric crossing decompositions

Research manuscript · Version 0.2 · 17 December 2026

## Abstract

The coefficient \(2/3\) studied here belongs to a restricted class of five-party recovery schemes with bounds on both the number of output labels per summand and the matrix rank at each label. We ask how many direct-sum copies of a fixed input tensor are needed to place two disjoint subset labels at a central site and simultaneously produce two prescribed equality tensors. This cost equals the minimum dimension of an additional shared GHZ resource. We work over the complex numbers and require exact local linear maps. For each fixed density \(t\) of unused positions, we take the upper exponential rate in the ground-set size, then study its coefficient on the scale \(t\log_2(1/t)\) as \(t\) tends to zero. We prove that the restricted class has coefficient \(2/3\). For unrestricted maps, a rank-one factor on one pair of sites and a rank-two factor on the other yield an upper bound below \(0.660081544368\). A symmetric-power construction gives an upper bound below \(0.658352970701\). The tensor identities are exact at every size used in the constructions. The numerical bounds concern successive limits.

## 1. The recovery problem

### 1.1. Inputs, outputs and resources

Each position is in the first set, in the second set, or unused. Fix the counts of these three possibilities to be \(m,m,\ell\), respectively. Thus \(n=2m+\ell\). Write \(p\sim z\) for disjoint \(m\)-subsets of \([n]=\{1,\ldots,n\}\). We use
\[
 N=\binom nm,\qquad d=\binom{n-m}{m}=\binom{m+\ell}{\ell},
 \qquad L=2^{n+1}.
\]
There are \(Nd=\binom n\ell\binom{2m}m\) ordered pairs. All logarithms are binary. All tensors are unnormalised over \(\mathbb C\).

The first label initially appears at A and D and the second at B and E. C initially has four independent equality wires, one to each other party. Our task is to give C both labels while retaining the first at A and the second at B and producing independent equalities on AE and BD. In particular the endpoints change from AC, BC, CD, CE to AE, BD. We fix the same width \(L\) for each input and output wire to compare schemes at a common capacity. This choice provides space for the half-word labels in Section 3. We make no minimality claim for the width.

With all wire indices ranging over \([L]\), define
\[
\begin{aligned}
 U&=\sum_{p\sim z}\sum_{u,v,f,e}
 |p,u\rangle_A|z,v\rangle_B|u,v,f,e\rangle_C|p,f\rangle_D|z,e\rangle_E,\\
 V&=\sum_{x\sim y}\sum_{i,j}
 |x,i\rangle_A|y,j\rangle_B|x,y\rangle_C|j\rangle_D|i\rangle_E .
\end{aligned} \tag{1}
\]
We call \((x,y)\) a flag. The word “recovery” refers to generating the tensor \(V\) exactly. The summation allows an individual input pair to contribute to different output pairs.

For a decomposition \(\mathcal D\) of length \(b(\mathcal D)\) we require
\[
 V=\sum_{\beta=1}^{b(\mathcal D)}
 (A_\beta\otimes B_\beta\otimes C_\beta\otimes D_\beta\otimes E_\beta)U .
 \tag{2}
\]
A summand is called a branch. The five linear maps in a branch are fixed in advance and act only on their respective input factors. A branch can contain incorrect terms which cancel in the sum. We charge for the number of branches. Matrix description length and coefficient size are unrestricted.

Let \(k(n,m)=\min_{\mathcal D} b(\mathcal D)\). Write \(S\preceq T\) if \(S\) is obtained from \(T\) by local linear maps [CLSW]. Restricting a map to each direct summand, or concatenating the maps at each site, proves the equivalence of (2) to \(V\preceq U^{\oplus b(\mathcal D)}\). With the five-party diagonal tensor \(\Delta_q^{(5)}=\sum_{a=1}^q |a\rangle^{\otimes5}\), we have
\[
 U^{\oplus q}\cong U\otimes\Delta_q^{(5)} .
\]
Indeed, at each site one identifies the \(a\)-th summand with the original space carrying label \(a\). This identity is a local change of coordinates. Thus \(k(n,m)\) is the smallest local dimension of an additional shared GHZ tensor permitting the restriction. That resource can be consumed. The model imposes no communication during the maps and no quantitative success-probability requirement.

Every spectral point \(F\) on the semiring of five-party tensors is monotone under restriction and additive on direct sums [CVZ]. Therefore
\[
 F(V)\le k(n,m)F(U).
\]
This is a lower-bound principle for the exact problem. We do not assume equality after optimising over \(F\). In particular, increasing \(n\) changes the prescribed composition and the wire width.

### 1.2. Rates and main results

For \(0<t<1\), define
\[
 \Gamma(t)=\limsup_{\substack{n\to\infty\\ \ell/n\to t}}
       \frac{\log k(n,m)}n,\qquad
 \gamma=\limsup_{t\downarrow0}\frac{\Gamma(t)}{t\log(1/t)} .
 \tag{3}
\]
The inner upper limit is over all integer instances \(n=2m+\ell\) approaching the indicated density. Equivalently take the supremum of the upper limits over such sequences. Throughout the paper statements on the scale of powers of \(d\) use this order of limits. Indeed \(\log d=\ell\log(n/\ell)+O(\ell)\) uniformly at small positive densities by the elementary binomial bounds.

**Theorem 1 (asymmetric crossing).** Put \(h=8192\), \(M=h(h+1)/2\). For the unique positive root \(\alpha_1\) of
\[
 M2^{-38\alpha_1}+h2^{-26\alpha_1}=1,
 \tag{4}
\]
we have
\[
 \gamma\le\alpha_1<0.660081544368<\frac23 .
\]

We use \(H_2(v)=-v\log v-(1-v)\log(1-v)\), with \(0\log 0=0\). The base of the natural logarithm is denoted by \(e\) in numerical estimates.

Section 3 proves Theorem 1 independently of the comparison class and of the higher-degree construction. Section 4 defines the restricted minimum \(k_{\mathcal B}\) and proves its coefficient is \(2/3\) (Theorem 4). The lower bound there applies only when every branch satisfies both restrictions. A separate rank test explains how the local factors can evade a different obstruction (Proposition 5). Section 5 gives the stronger symmetric-power bound and a comparison of explicit rates at fixed density. The appendices contain the comparison proofs and numerical certificates.

## 2. Related work

**Exact sums and tensor resources.** Restriction, degeneration and asymptotic restriction give different transformation questions [CLSW]. Here the representation is an exact sum at each size. Diao [Diao, Theorem F.1] determined an exact sum complexity with the original five parties maintained throughout. For a stabilizer target \(\Gamma_N^{\otimes m}\) the minimum number of summands from path resources \(Y_{m,p}\) is \(N^m\), with the parameter \(p\) allowed to vary between summands. In (2) every summand uses the same disjoint-set tensor \(U\), and the target specifies a joint label at C and two equality wires. This places our problem within the study of exact sums while imposing a different input and output constraint.

**Crossings.** A symmetric matrix–vector product gives the local identity in Section 3.1 by substitution [Sol, slide 11]. Ye and Lim [YL, Theorem 10] establish its bilinear complexity. The two crossing cuts are also central to the shifted crossing and common exponent results of [OAI, Theorem 4.1 and Corollary 6.2]. Peng [Peng, Corollary 2] studies restricted partition rank. Bulgaru [Bul, Theorem 1.1] studies the sum of geometric means of two flattening ranks.

Zhou [Zho, Lemma 6.6] controls the product of two factorisation lengths for each individual crossing piece, whereas Pokutta [Pok, Theorems 1 and 2] controls the number of rank indices per cut and their fusion across wires. Our construction additionally specifies which indices each site can read and counts the direct-sum copies needed to generate the labels and both equalities together. The example in Section 3.2 shows why the two flattening ranks alone do not specify the cost of one local term in our construction. It leaves open the possibility of reorganising other crossing decompositions for this task.

**Other ingredients.** The incidence inverse in Appendix A is a special case of [ABF, Theorem 2.3]. Its two successive interpolations use central coefficient extraction as in [Dut, Theorem 1], with the second node set conditional on the first choice. The matching masks use a complex minrank constraint of the kind discussed in [GRW]. Our contribution is the combination of local access rules, an explicit implementation on disjoint subsets, and the cost calculation that gives the two stopping weights in (4).

## 3. Proof of Theorem 1

### 3.1. A digit with unequal factor ranks

In the order A, B, D, E, let \(T_{abde}=\delta_{ae}\delta_{bd}\) and \(S_{abde}=\delta_{ad}\delta_{be}\), with digit width \(h\). Let \(e_i\) denote the coordinate vectors and \(\mathbf 1\) the vector of ones. Use the triples
\[
 (v,p,q)=(e_i+e_j,e_i,e_j)\quad(i<j),\qquad
 (e_i,e_i,2e_i-\mathbf1)\quad(1\le i\le h).
\]
Then
\[
 T=\sum_{(v,p,q)}(v\otimes v)_{AB}\otimes
       (p\otimes q+q\otimes p)_{DE}-S . \tag{5}
\]
To see this, expand a symmetric matrix \(Z\) in the matrices \(vv^\top\). Off-diagonal entries force the coefficients of \((e_i+e_j)(e_i+e_j)^\top\) to be \(Z_{ij}\). The remaining coefficient of \(e_ie_i^\top\) is \(2Z_{ii}-\sum_j Z_{ij}\). Substitute \(Z=e_de_e^\top+e_ee_d^\top\). The entries of this matrix are those of \(T+S\) with \(d,e\) fixed.

Call the \(M\) displayed summands of the sum type X and the single correction \(-S\) type Y. In X the AB matrix has rank one and the DE matrix has rank two. For the diagonal correction triples its principal minor on \(i\) and any \(j\ne i\) has determinant \(-1\). In Y there are independent equalities of size \(h\) on AD and BE. The sign can be applied at C.

### 3.2. Local form and what the cuts omit

**Definition 2 (local form of a digit term).** For a width \(H\ge2\) we use exact digit expansions into finitely many terms. Type \(i\) has \(M_i\) choices of term. For a fixed term of that type we require the form
\[
 \sum_{l=1}^{K_i}\sum_{r'=1}^{K_i}\sum_{s=1}^{R_i}
 c_s\,a_l\otimes b_{r'}\otimes d_{l,s}\otimes e_{r',s},
 \qquad K_iR_i\le H. \tag{6}
\]
The vectors live at A, B, D, E in that order. The two independent indices \(l,r'\) are called histories. The switch \(s\) is common to D and E. All vectors and \(c_s\) may depend on the fixed term. C will know the term and \(s\). In particular (6) never requires C to evaluate an arbitrary coefficient coupling the two histories. In (5) the triples \((M_i,K_i,R_i)\) are \((M,1,2)\) and \((1,h,1)\).

**Example (equal cut ranks, different local requirements).** Put \(e=e_1\) and consider
\[
 P_1=(ee^\top)_{AB}\otimes I_{DE},\qquad
 P_2=I_{AB}\otimes(ee^\top)_{DE}.
\]
The following are ranks of the indicated flattenings for width \(H>1\).

| Piece | AB versus DE | AD versus BE | A alone | B alone |
|---|---:|---:|---:|---:|
| \(P_1\) | 1 | \(H\) | 1 | 1 |
| \(P_2\) | 1 | \(H\) | \(H\) | \(H\) |

In a single term (6) the A and B ranks are each at most \(K_i\). The AD versus BE rank is at most \(R_i\) because at fixed switch the two history sums separate. For \(P_1\) take \(K_i=1,R_i=H\), using the same coordinate vector on D and E for each switch. A single representation of \(P_2\) would require \(K_i\ge H\) and \(R_i\ge H\), incompatible with the product budget. This is a distinction for one term. It gives no lower bound on the cost of all possible decompositions of \(P_2\).

### 3.3. The stopping tree

For a path of \(D\) term choices, with successive types \(i_1,\ldots,i_D\), put
\[
 \lambda=D\log H,\quad \theta=\sum_{j=1}^D\log K_{i_j},\quad
 \sigma=\sum_{j=1}^D\log R_{i_j},\quad W=3\lambda-\theta-\sigma.
\]
These are totals in bits. The Cartesian products of histories and switches in (6) have sizes \(K=2^\theta\) on each side and \(R=2^\sigma\) for the common switch. The scalar is the product of the digit scalars. Each step adds
\[
 w_i=\log\frac{H^3}{K_iR_i},\qquad 2\log H\le w_i\le3\log H. \tag{7}
\]
The allocation below explains \(W\). A leaf is a formal term of the expansion. It will generally take several branches of (2) to realise a leaf.

Write \(B_n=\log(n/\ell)\), \(b=\lfloor B_n\rfloor\), \(j=b-8\) and take \(b\ge24\). Stop at the first \(W\ge j(\ell-16)-3\log H\). At each sufficiently large size at fixed small density, the threshold is positive and
\[
 2\lambda\le W\le j(\ell-16).
\]
Thus for the maximum depth \(D_{\max}\), \(D_{\max}\log H\le j(\ell-16)/2\le n+1\). Expand the two output equalities at the common virtual width
\[
 L'=H^{D_{\max}}\lceil L/H^{D_{\max}}\rceil\le 2L .
\]
The input width stays \(L\). Use a common ordering of the radix-\(H\) prefix and remaining coordinates at all four output endpoints. At an internal vertex replace the next pair of matching digits by its exact expansion, leaving the other digits untouched. A depth-\(D\) leaf has remaining equality widths \(L'/H^D\) on both AE and BD. The sum over all leaves is the original pair of equalities of width \(L'\), since each substitution was an identity. Project all four endpoints to their first \(L\) coordinates by the same ordering. This also works when \(H\) is not a power of two.

**Lemma 3 (cost of one leaf).** For a fixed digit expansion satisfying Definition 2, all flags, the given digit term sequence, and the two remaining suffix equalities of a leaf can be realised using at most
\[
 2^{\theta+O(\ell+b+\sqrt n+\log n)} \tag{8}
\]
branches. The constants are uniform over the leaves and sufficiently small positive densities. They may depend on the fixed digit expansion.

### 3.4. Constructing the word labels

*Proof of Lemma 3.* Use the integers
\[
 g_0=\lfloor n/8\rfloor,\quad
 \zeta=\left\lceil\frac{\theta+2}{2j}\right\rceil,\quad
 r=\lceil\lambda/j\rceil+4,\quad f_0=r-2\zeta,\quad q=g_0-\zeta .
\]
Since \(\theta\le\lambda\) and \(j\ge16\), \(2\zeta\le\lambda/j+2/j+2\le r\). Also \(2r\le 2\lambda/j+10\le\ell-6\).

Reserve two ordered pools of \(2g_0\) positions each and two disjoint fixed sets of size \(f_0\), one for each output. The exterior has
\(n_0=n-4g_0-2f_0=2m_0+\ell\) positions. Each input word must use \(q\) points per pool, none of the fixed positions, and \(m_0+r\) exterior points. The sum is \(m\). Each output word uses \(g_0\) per pool, its fixed set and \(m_0\) exterior points. We call one such layout with its local tables a cell. A common permutation of positions changes the layout at all sites.

Write \(p=(p_1,p_2,p_0)\), \(z=(z_1,z_2,z_0)\) for the two pool restrictions and the exterior. Set
\[
 P_0=\binom{2g_0}q,\qquad Q=\binom{g_0+\zeta}{2\zeta}.
\]
In the graph on \(q\)-sets of a pool each word has \(Q\) disjoint neighbours. By Hall's theorem there is an injection \(F\) from the \(q\)-sets into containing \(g_0\)-sets. Indeed the ratio of the left and right degrees of the inclusion graph is \(\binom{2g_0}{g_0}/P_0\ge1\), giving Hall's inequality by counting incident edges. Identify the pools in a fixed order. The two anchors \(a=z_1,\ c=p_2\) determine A's pool outputs
\[
 (\overline{F(a)},F(c))
\]
and B's complementary outputs. Either pair of outputs determines both anchors.

Choose one colouring of the common pool alphabet with \(2Q\) colours, initially assigning independent uniform colours to the words. For an anchor and a fixed neighbour, call the neighbour private if the anchor is its only disjoint neighbour of that colour. This has probability \((1-1/(2Q))^{Q-1}\ge1/2\). Fix a colouring attaining at least \(P_0Q/2\) private incidences. At least \(P_0/3\) anchors have at least \(Q/4\) private neighbours, since otherwise the total would be smaller. Call those anchors good. For sufficiently large \(n\), \(g_0\ge n/9\) and \(2\zeta\le\ell/2\). Consequently
\[
 Q\ge(g_0/(2\zeta))^{2\zeta}\ge 2^{2\zeta j}\ge4K.
\]
Select and number \(K\) private neighbours at each good anchor. Given a colour and a selected neighbour the table returns at most one anchor and history. By Cauchy–Schwarz at least
\[
 \frac{(P_0/3)^2}{2Q}=\frac{P_0^2}{18Q} \tag{9}
\]
ordered pairs of good anchors have the same colour. We use all such pairs in the cell. This counts a single common colour constraint, even though the two histories are independent.

### 3.5. The five local maps

A deletion index is the index, in a fixed ordering, of a choice of \(r\) elements to remove from a word of size \(m_0+r\). A hole \(Z\) is a subset of the exterior of size \(\ell-2r\). Define
\[
 D_0=\binom{m_0+r}r,\qquad W_0=\binom{n_0}{\ell-2r},
 \qquad F_0=\left\lfloor\frac L{\max(D_0,W_0(2Q)R)}\right\rfloor .
\]
Use the following fields within the four input indices. Positions are numbered from zero to \(F_0-1\).

| Wire | Fields besides the position | Number of field choices |
|---|---|---:|
| AC, BC separately | deletion index | \(D_0\) |
| CD, CE separately | hole, colour, common switch | \(W_0(2Q)R\) |

All unused coordinates, invalid types, failed table lookups and failed tests map to zero. Tables and the ordering of the output intervals are fixed before applying the maps. A tag is a fixed injective encoding of a half-word and an anchor. The first tag contains the first half of \(p_0\) and \(a\). The second contains the second half of \(z_0\) and \(c\). Either half has length at most \(\lceil n_0/2\rceil\), so independent of the flag both tag alphabets have size at most \(2^{n/2+1}\).

For each of AE and BD choose a suffix interval of length at most \(|\mathcal S|\), where \(\mathcal S\subseteq\{0,\ldots,\lfloor F_0/2\rfloor-1\}\) has no nonconstant three-term arithmetic progression. Section 3.6 bounds its size and shows \(2^{n/2+1}<F_0/2\). Index the interval with a subset of \(\mathcal S\) common to its two endpoints. Use the same reflection constant \(s_{\max}=\max\mathcal S\) also for short intervals. At tag \(\tau\), the first endpoint accepts position \(\tau+s_1\) and the other accepts \(\tau+s_{\max}-s_2\), with \(s_1,s_2\) in their interval's subset. Each endpoint outputs the corresponding suffix index. Thus all positions fit.

The following table specifies the data read by each map on a basis input. A guessed anchor is used locally wherever the actual one has not yet been identified. The four digit vectors refer to the tensor products of (6) over the path.

| Map | Input | Action |
|---|---|---|
| A | \(p,u\) | Look up \((\hat a,l)\) from \(p_1\) and the colour of \(c=p_2\). Form the pool outputs using \((\hat a,c)\), include A's fixed set and delete from \(p_0\) using \(u\). Use \((p_0^{(1)},\hat a)\) for the first AE position. Emit the resulting word, \(a_l\) and the AE suffix. |
| B | \(z,v\) | Look up \((\hat c,r')\) from \(z_2\) and the colour of \(a=z_1\). Use the complementary pool outputs for \((a,\hat c)\), B's fixed set and the deletion from \(z_0\). Use \((z_0^{(2)},\hat c)\) for the first BD position. Emit the resulting word, \(b_{r'}\) and the BD suffix. |
| D | \(p,f\) | Check the colour of \(c\) against \(f\), check \(p_0\cap Z=\varnothing\) and obtain \(l\) as at A. Predict \(z_0\) by complementing \(p_0\) outside \(Z\). Use the predicted second half and \(c\) for the reflected BD position. Emit \(d_{l,s}\) and the BD suffix. |
| E | \(z,e\) | Check the colour of \(a\) against \(e\), check \(z_0\cap Z=\varnothing\) and obtain \(r'\) as at B. Predict \(p_0\) by complementing \(z_0\) outside \(Z\). Use the predicted first half and \(a\) for the reflected AE position. Emit \(e_{r',s}\) and the AE suffix. |
| C | \(u,v,f,e\) | Check agreement of holes, colours and switches. Decode both tags from positions, reconstruct the exterior inputs, apply the deletion indices and check the completion and cell assignment below. Emit the flag with coefficient \(c_s\). |

We justify these local tests in their logical order. First, D, E and C force the actual anchors to have equal colours. Since \(p_1\) is disjoint from the actual \(a\), privacy implies \(\hat a=a\). Likewise \(\hat c=c\). The exterior inputs are disjoint, both avoid the same hole, and their sizes sum to \(n_0-|Z|\). They are therefore complementary outside \(Z\). Both predictions are correct. The tags of the two endpoints of each pair now agree.

For each pair C subtracts \(s_{\max}\) from the sum of the positions and divides by two. It checks that the result is a valid integer tag and that the first position minus this tag is in the assigned subset of \(\mathcal S\). This difference equals \((s_1+s_2)/2\), so \(s_1=s_2\) and the decoded tag equals the common tag. C recovers both exterior inputs from the two half-words and the hole by complementation. It checks their sizes, their avoidance of the hole, the anchor pair and its colour, then computes the exterior outputs. The anchors determine both pool outputs. C knows the fixed sets.

There can be many exterior input pairs completing a flag. Here C accepts a single one. Among the \(\ell\) exterior positions outside both output words, assign the first \(r\) to the first input and the next \(r\) to the second, in the fixed exterior order. The rest form the hole. Appendix A uses a different rule and sums all completions.

Conversely, fix a flag of this cell, both suffix indices in the chosen intervals, one history on each side and a switch. The two anchors follow from the flag. The chosen private neighbours supply the two missing pool words. The canonical completion fixes the two exterior input words, both deletions and the hole. All four positions and the remaining fields are now fixed and accepted. Thus each such tuple has exactly one input path. Summing over histories and switches gives precisely (6) for the path of digits. In particular, C never needs a scalar depending on the histories, and the \(K^2R\) choices are summed inside the branch. Equality of all digit indices is required only after combining the terms of the expansion.

### 3.6. Counting the branches of a leaf

For \(v\le n,\ 0\le u\le\min(v,\ell)\), the bound \(\binom vu\le(ev/u)^u\) for \(u>0\) gives
\(\log\binom vu\le ub+3\ell\). Indeed \(u\log(e\ell/u)\le\ell\log e\) and \(B_n-b<1\). Also
\[
 rb=\lambda+O(\ell+b),\qquad 2\zeta b=\theta+O(\ell+b),
\]
using \(b=j+8\) and \(\lambda\le j(\ell-16)/2\). Consequently \(\log D_0\le\lambda+O(\ell+b)\) and \(\log(2Q)\le\theta+O(\ell+b)\). On CD and CE the logarithm of the field count is at most
\[
 (\ell-2r)b+\theta+\sigma+O(\ell+b)
 =\lambda+\ell b-W+O(\ell+b).
\]
Here \(0\le\ell b-W\le 8\ell+16j+3\log H\). The two deletions reduce the hole cost by about \(2\lambda\), and the digit prefix frees another \(\lambda\) bits of suffix capacity. Balancing those three contributions against the colour and switch costs explains (7). The maximum of the field counts controls the common position alphabet because each of the four wires has its own width \(L\).

It follows that \(F_0\ge L\,2^{-\lambda-O(\ell+b)}\). The inequality \(2^{n/2+1}<F_0/2\) holds at sufficiently small fixed density for large \(n\) since \(\lambda/n\le(\ell/n)B_n/2\). For completeness let \(d_0=\lfloor\sqrt{\log(F_0/2)}\rfloor\). Use \(d_0\) digits in base \(2^{d_0}\), each strictly less than half the base. Among equal squared Euclidean norm classes choose one of largest cardinality. There are at most \(1+d_0 2^{2d_0}\) classes. The integers lie in the first half of the position alphabet. Addition of two such digit vectors and doubling introduce no carries. A midpoint of two vectors of the same norm has that norm only for identical endpoints. We obtain
\[
 |\mathcal S|\ge F_0\,2^{-O(\sqrt n)}.
\]
Partition each suffix of width \(L'/H^D\) into intervals of this size, allowing a short last interval. There are \(2^{O(\ell+b+\sqrt n)}\) pairs of intervals.

By (9) a cell covers at least
\[
 \Omega=\frac{P_0^2}{18Q}\binom{n_0}{\ell}\binom{2m_0}{m_0}
\]
flags. To bound the ratio \(Nd/\Omega\), use \(P_0\ge 2^{2g_0-\zeta}/(2g_0+1)\). This follows from the central layer bound, since the successive ratios in moving \(\zeta\le\ell/4\) layers down are at least \(1/2\) at the densities under consideration. Also
\[
 \binom n\ell/\binom{n_0}\ell\le4^\ell,\qquad
 \binom{2m}m/\binom{2m_0}{m_0}\le(2m_0+1)2^{4g_0+2f_0}.
\]
For the first bound use \(n_0-\ell+1\ge n/4\), and for the second use \(2m-2m_0=4g_0+2f_0\). This gives \(Nd/\Omega\le Q\,2^{O(\ell+\log n)}\).

The permutation group on \([n]\) acts transitively on flags. Taking \(\lceil(2n+1)Nd/\Omega\rceil\) independent uniform permutations leaves at most \(Nd\exp(-2n-1)<1\) flags uncovered in expectation, since \(Nd\le3^n\). Fix a cover. Designate one covering cell for each flag and let C discard other occurrences after decoding. Each cell and interval pair requires one branch. Multiplication of these counts proves (8). \(\square\)

### 3.7. Summing variable depths

Choose \(\alpha>0\) so that
\[
 \sum_i M_i K_i\,2^{-\alpha w_i}=1. \tag{10}
\]
For the expansions used here the left side starts above one and decreases strictly to zero. Assign each individual child of type \(i\) the fraction \(K_i2^{-\alpha w_i}\) of its parent's mass. This accounts separately for the \(M_i\) choices and the single history factor from (9). Conservation of mass on the finite tree gives
\[
 \sum_{\text{leaves}}2^\theta 2^{-\alpha W}=1,\qquad
 \sum_{\text{leaves}}2^\theta\le2^{\alpha j(\ell-16)} .
\]
The cell construction is applied once per completed leaf. No cell cost is charged at an internal vertex. Lemma 3 yields
\[
 \log k(n,m)\le\alpha j(\ell-16)+O(\ell+b+\sqrt n+\log n).
\]
After the inner upper limit this is \(\Gamma(t)\le\alpha t\log(1/t)+O(t)\), which gives \(\gamma\le\alpha\).

In (5) use \(h=H=2^{13}\). Type X has \(33\,558\,528\) choices, \(K_X=1,R_X=2\) and weight \(3\cdot13-1=38\). Type Y has one choice, \(K_Y=h,R_Y=1\) and weight \(3\cdot13-13=26\). The factor \(h\) for Y in (10) is its history cost. Thus (10) becomes (4). The strict numerical bound is certified in Appendix C. This proves Theorem 1. \(\square\)

## 4. Scope of the two-thirds benchmark

### 4.1. A restricted minimum

At a flag \(i=(x,y)\), select the word \(x\) at A, the word \(y\) at B and the entire output label \((x,y)\) at C. Leave all four output wire indices free. Write \(T_{\beta,i}\) for this four-way block of a branch **after** summing its internal indices. We use one fixed flattening in each rank argument.

For each branch choose an even number \(b_0\) of reserved positions, with complementary output words on them, and put \(n_0=n-b_0=2m_0+\ell\). Require \(m_0\ge0\), \(0\le2r\le\ell\) with integral \(r\). Define
\[
 E_0=\binom{n_0}{\ell}\binom{2m_0}{m_0},\quad
 G=\binom{\ell}r\binom{\ell-r}r,\quad
 D_0=\binom{m_0+r}r,\quad W_0=\binom{n_0}{\ell-2r}.
\]
There are \(E_0\) exterior flags and \(G\) ways to extend such a flag to disjoint exterior inputs by adding \(r\) points on each side.

Let \(\mathcal B\) consist of decompositions in which each branch has such a layout and satisfies both caps
\[
 \#\{i:T_{\beta,i}\ne0\}\le2^{b_0}E_0,\qquad
 \operatorname{rank}_{AB|DE} T_{\beta,i}
    \le L^2G/\max(D_0,W_0)^2\quad\text{for every }i . \tag{11}
\]
Only matching blocks are counted. Layouts and parameters may vary from branch to branch. Let \(k_{\mathcal B}(n,m)\) be the minimum of \(b(\mathcal D)\) in this class, with the empty minimum taken as infinity. Define \(\Gamma_{\mathcal B}\) and \(\gamma_{\mathcal B}\) by (3) using \(k_{\mathcal B}\). Since \(k\le k_{\mathcal B}\), a lower bound on \(k_{\mathcal B}\) does not transfer to \(k\).

**Theorem 4 (restricted benchmark).** As \(t\downarrow0\), with \(H_2\) denoting binary entropy,
\[
 \Gamma_{\mathcal B}(t)=\frac23 t\log(1/t)+
 \left(\frac{2\log e-H_2(2/3)}3-\frac23\right)t+o(t).
 \tag{12}
\]
In particular \(\gamma_{\mathcal B}=2/3\).

*Proof.* On each matching flag the AB versus DE matrix of \(V\) is a permutation matrix of rank \(L^2\). Rank subadditivity gives
\[
 Nd L^2\le\sum_{\beta,i}\operatorname{rank}_{AB|DE}T_{\beta,i}
 \le b(\mathcal D)L^2
 \max_\beta\frac{2^{b_0}E_0G}{\max(D_0,W_0)^2}. \tag{13}
\]
For the stated restricted lower bound we optimise the resulting estimate over all admissible parameters. Appendix A gives the details and the upper construction. For fixed parameters the construction matches the rate using its actual anchor count in the flag cap. Replacing that count by \(2^{b_0}\) yields the relaxation in (13), whose first two terms agree with the construction as in (12). \(\square\)

### 4.2. A separate test with explicit index spaces

A second calculation uses the AD versus BE flattening. It does not assume the second cap of (11). We specify its hypotheses separately.

1. In each branch use two pools of even sizes summing to \(b_0\) and an exterior as above. Pool outputs on the two sides are complementary half-sets. With \(p,z\) as in Section 3.4 the anchors are \(z_1,p_2\). The output exterior words \(x_0,y_0\) arise from deletions from \(p_0,z_0\). For fixed \(p_0,x_0\) the admissible AC vectors lie in **one** space of dimension at most \(L/D_0\), independent of the other input word. Impose the analogous condition for \(z_0,y_0\) on BC. The two exterior inputs fix a common hole, with one space on each of CD and CE of dimension at most \(L/W_0\) for that hole.
2. At a fixed exterior flag the remaining output label can be read from either output word and from C. A matching label fixes the actual anchors \(z_1,p_2\) in its contributing inputs. Assume a bound \(P'_0\le2^{b_0}\) on both the number of labels and the number of possible input pool words on either side. With the exterior inputs and the anchors fixed, the two remaining neighbour sums separate over AD and BE before acting on the central matrix.
3. First assume the output labels within a branch match across A,B,C. Wire coordinates may disagree. Appendix A.4 permits mismatched pool labels with an explicit extra factor.

At a nonzero matching block let \(a_i,b_i,z_i\) be the ranks across A alone, B alone, and AD versus BE, respectively. Set \(\nu=\max(1,\max_i z_i/(a_i b_i))\) at the given branch and exterior flag, with value one if there are no nonzero blocks.

**Proposition 5 (necessary rank ratio).** Under these hypotheses, with \(V_0=\binom\ell r\),
\[
 b(\mathcal D)^3\max_{\beta,\,\mathrm{exterior\ flag}}
 (2^{4r}V_0^2\nu)\ \ge\
 \frac{\left(\binom n\ell\right)^2}{(2m+1)^3}. \tag{14}
\]
In particular \(b(\mathcal D)\le d^{2/3-\eta+o(1)}\) for fixed \(\eta>0\) requires \(\max\nu\ge d^{3\eta-o(1)}\) in the successive limits.

*Proof.* Fix a branch and an exterior flag. For each of the \(G\) completions, the AD input dimension to the central matrix is at most \(L^2/(D_0W_0)\). The two neighbour sums act separately on its two sides, so
\[
 z_i\le G L^2/(D_0W_0).
\]
For the A rank there are \(V_0\) possibilities for the first exterior input and at most \(P'_0\) pool words. Each fixes one allowed deletion space once the first exterior output is fixed. The common label at A and C puts the A flattening in block direct-sum form. The same argument applies to B. Thus
\[
 \sum_i a_i,\ \sum_i b_i\ \le P'_0 V_0 L/D_0 .
\]
For \(Z_*=\sum_i z_i/L^2\) use the first bound directly, then take its geometric mean with \(z_i\le\nu a_i b_i\) and apply Cauchy–Schwarz. This gives
\[
 Z_*\le\frac{P'_0 G}{D_0W_0},\qquad
 Z_*\le\frac{P'_0 V_0}{D_0}\sqrt{\frac{\nu G}{D_0W_0}} .
\]
Multiplying the first estimate by the square of the second yields
\[
 Z_*^3\le\frac{(P'_0)^3 G^2 V_0^2\nu}{D_0^4 W_0^2}.
\]
Each target flag has AD rank \(L^2\), so \(Nd\le b(\mathcal D)\max(E_0 Z_*)\). Count exterior input pairs with two deletions, first by output flag and next by hole, to obtain
\[
 E_0G=D_0^2 W_0\binom{2m_0+2r}{m_0+r}. \tag{15}
\]
Substitute (15) twice in the cubed estimate. Use \(P'_0\le2^{b_0}\), \(E_0\le\binom n\ell 2^{2m_0}\), \(\binom{2m_0+2r}{m_0+r}\le 2^{2m_0+2r}\) and \(\binom{2m}m\ge2^{2m}/(2m+1)\). Since \(2m=2m_0+b_0\), this proves (14). Finally \(2r\le\ell\), \(V_0\le2^\ell\), and both \(\log d\) and \(\log\binom n\ell\) are asymptotic to \(\ell B_n\) in our order of limits. \(\square\)

### 4.3. What the all-X and all-Y leaves do

To apply Proposition 5 to Section 3, absorb both fixed sets into the first pool. Its half-size becomes \(g_0+f_0\) and its input still has \(q=g_0-\zeta\) points. Do not allow inputs to use the fixed positions. Adjoin B's fixed set to \(F(a)\) so its complement contains A's fixed set. The two deficits are \(\zeta+f_0,\zeta\), with sum \(r\). The product of the original pool word counts bounds both the label and input counts. The decoding in Section 3.5 ensures correct flags and the separate neighbour sums.

Take \(h=H=8192\). For large sizes \(H^{D_{\max}}\) divides \(L\), so no final truncation occurs. Fix an active cell and interval pair of lengths \(I,J\), a matching flag, and a leaf with \(x\) X digits and \(y\) Y digits. Matrix ranks multiply on tensor products. An X digit contributes ranks \((1,1,2)\) to A, B and AD. A Y digit contributes \((h,h,1)\), and the suffix equalities contribute \((I,J,IJ)\). Thus
\[
 (a_i,b_i,z_i)=(h^y I,h^y J,2^x IJ),\qquad
 \nu=\max(1,2^{x-26y}).
\]

**All X.** Here \(38x=j(\ell-16)+O(1)\), so \(\log_d\nu\to1/38\). This exceeds \(2-3\alpha_1\), approximately \(0.01975537\), as required for consistency with (14). Large \(\nu\) is a necessary test only. The upper bound comes from the full expansion.

**All Y.** Here \(26y=j(\ell-16)+O(1)\) and \(r=\ell/2+O(1)\). Select a longest pair of suffix intervals and a cell with an assigned flag. By the interval count of Section 3.6,
\[
 \operatorname{rank}_{AB|DE}T_{\beta,i}=h^{2y}IJ\ge L^2d^{-o(1)} .
\]
In this layout \(D_0=d^{1/2+o(1)}\) by the binomial bounds and \(G\le3^\ell=d^{o(1)}\). The second cap in (11) is at most \(L^2d^{-1+o(1)}\). Hence this branch exceeds its own layout's rank cap. The example identifies the failing condition for that layout. The strict separation of the two optimised coefficients follows from Theorems 1 and 4.

These arguments use different leaves for different questions. The proof never sums the smaller of the two crossing ranks on a branch-by-branch basis.

## 5. Symmetric powers and fixed densities

**Theorem 6 (symmetric powers).** Fix integers \(P\ge1,h\ge2\), and put \(S_j=\binom{h+j-1}j,\ H=S_P\). For \(0\le u\le P\), let
\[
 M_u=S_{2u},\qquad K_u=S_{P-u},\qquad R_u=\binom{2u}u .
\]
If \(K_uR_u\le H\) for all \(u\), the root \(\alpha_P\) of (10) with these parameters satisfies \(\gamma\le\alpha_P\). The sufficient condition \(h\ge4P\) follows from \(H/K_u\ge(h/P)^u\ge4^u\ge R_u\). In particular
\[
 \alpha_2<0.659130202983\quad(h=46325),\qquad
 \alpha_{10}<0.658352970701\quad(h=2282018).
\]
We make no optimality claim for the choices of \(h\).

*Proof.* Use homogeneous polynomials of degree \(P\) at the four endpoints. Here \(T=(a\cdot e)(b\cdot d)\) and \(S=(a\cdot d)(b\cdot e)\) with bilinear pairings. In the monomial bases \(T^P\) becomes two equalities of width \(H\) upon dividing each A and B coordinate by its corresponding multinomial coefficient. Set
\[
 X_u=[v^u](a\cdot(d+ve))^u(b\cdot(d+ve))^u
     =\sum_{i=0}^u\left(\binom ui\right)^2 T^i S^{u-i}.
\]
The triangular system \(\sum_{u=i}^P c_u\left(\binom ui\right)^2=\mathbf1_{i=P}\) has unit diagonal. Therefore \(T^P=\sum_{u=0}^P c_u S^{P-u}X_u\). For instance \(T^2=X_2-4SX_1+3S^2\).

For each weak composition \(\kappa\) of \(2u>0\) into \(h\) parts define
\[
 L_\kappa(x)=\frac1{\prod_i\kappa_i!}
 \prod_i\prod_{j=0}^{\kappa_i-1}\left(x_i-\frac{j}{2u}\sum_l x_l\right).
\]
Its value at the node \(\kappa\) is one. At any different node one coordinate is smaller and a factor vanishes. The number of nodes equals the dimension of the homogeneous polynomial space of degree \(2u\). Interpolate \((a\cdot x)^u(b\cdot x)^u\) in this basis, substitute \(x=d+ve\), and take the coefficient of \(v^u\).

There are \(M_u\) fixed choices of node. At a node, A and B use \((a\cdot\kappa)^u\) and \((b\cdot\kappa)^u\). A common switch selects which \(u\) of the \(2u\) indexed linear factors go to E and assigns the rest to D. Expanding \(S^{P-u}\) gives independent AD and BE monomial indices, each of size \(K_u\). Place their multinomial coefficients on A and B. Each site uses the linear map induced by multiplication of its two local polynomial factors. Apply the output normalisations on A and B. C supplies \(c_u/\prod_i\kappa_i!\) once. Thus C sees no history-dependent coefficient, as required by (6). The case \(u=0\) uses a constant node and one switch.

For \(P=1\) this gives the types and costs of (5). For \(P=2\) the type triples are \((1,H,1),(S_2,h,2),(S_4,1,6)\). Lemma 3 and (10) apply verbatim. Appendix C brackets the roots. \(\square\)

**Theorem 7 (comparison at fixed density).** For each fixed \(0<t\le2^{-16}\), after taking the upper limit over integer instances with \(\ell/n\to t\), the baseline estimate of Appendix A and the degree-ten estimate of Appendix B satisfy
\[
 \Gamma(t)\le U_{\rm sym}(t)<U_{\rm base}(t)-0.02217t .
 \tag{16}
\]
The proof in Appendix B uses its own stopping rule. The difference compares explicit upper bounds. It determines neither a gap between optimal costs nor the first finite size at which one construction uses fewer branches. Theorem 1 is independent of this comparison.

## 6. Outlook

The construction counts the common switch separately at every digit. It remains to determine how much of this cost can be shared when the output is restricted to subspaces invariant under permutations of several digits. Any such comparison must account for the output dimension retained by the restriction.

## Appendix A. The comparison class and the proof of Theorem 4

In these appendices \(B=\log(1/t)\), \(H_2\) is binary entropy, \(J(x,y)=xH_2(y/x)\) with continuous boundary values, and \([v]_+=\max(v,0)\). Use the actual density \(\ell/n\) when choosing the continuous parameters at each size, then pass to the limit. The symbols \(\lambda,\theta,\sigma\) denote the totals in Section 3. We work with the rates
\[
 (\bar\lambda,\bar\theta,\bar\sigma)=(\lambda,\theta,\sigma)/n,\qquad S=\bar\theta+\bar\sigma .
\]
Here \(S\) denotes a rate, distinct from the correction tensor in (5). All three rates are zero in the baseline. In the following formulas an inactive sector contributes zero to the rates and one choice to any count. The following construction is also used with crossing digits in Appendix B.

### A.1. Two pairs of pools

Reserve fractions \(\delta_h,\delta_i\) of the coordinates, leaving \(g=1-\delta_h-\delta_i\). Each active sector \(v\in\{h,i\}\) has two pools of size \(2l_v\) each, with \(l_v=\lfloor n\delta_v/4\rfloor\). Use \(l_v-z_v\) input points on each side of each pool and \(l_v\) output points, with the complementary outputs and the injection of Section 3. Let \(r=2(z_h+z_i)\), \(s_v=2z_v/n\), \(s_{\rm act}=r/n=s_h+s_i\). The number of possible anchor pairs in sector \(v\) has rate
\[
 j_v=\delta_v H_2(1/2-s_v/\delta_v)
\]
up to \(O(\log n/n)\). Omit unused sectors. The number \(z_v\) is a pool deficit. All four pools together use \(2(l_h+l_i)-r\) input points per side, so the exterior must contain \(m_0+r\) input points on each side, with \(m_0=m-2(l_h+l_i)\).

Sector \(h\) uses the private neighbours of Section 3.4 with \(K=2^{n\bar\theta}\) histories per side. Choose the least \(z_h\) with \(Q=\binom{l_h+z_h}{2z_h}\ge4K\). For \(K=1\) use \(z_h=0\) and one colour. The ratio of successive values of \(Q\) is
\((l_h+z+1)(l_h-z)/((2z+2)(2z+1))\).
Thus the count of colours has rate \(\bar\theta+O(\log n/n)\). Appendix B checks availability. Put \(z_i=r/2-z_h\). In the baseline \(l_h=z_h=0\) and no colour field is needed.

In sector \(i\), allow A and B to guess the anchor on the opposite side. The pool subscripts in the next two paragraphs refer only to this sector. Write \(q=l_i-z_i\) and \(M[p,a]=\mathbf1_{p\sim a}\) on the \(q\)-subsets of a \(2l_i\)-set. The matrix is invertible. Indeed for \(v_I(p)=\mathbf1_{I\subseteq p}\), \(|I|\le q\),
\[
 Mv_I=\binom{2l_i-q-|I|}{q-|I|}\sum_{J\subseteq I}(-1)^{|J|}v_J .
\]
Induction on \(|I|\) puts all these vectors in the image, including every coordinate vector. The diagonal coefficient is nonzero because \(q\le l_i\), and the indicators for \(|I|=q\) are precisely the coordinate vectors. See also [ABF, Theorem 2.3].

A weights its guess \(\hat a\) by \(M^{-1}[\hat a,p_1]\) and B uses \(M^{-1}[\hat c,z_2]\). D and E ignore the respective non-anchor words in this sector. A and B use the guesses in the output words and tags. Fix both guesses, the true anchors, the exterior data, the other sector and the physical wire positions. All remaining coefficients, including any erroneous decoding at C, are independent of \(p_1,z_2\) in this sector. Summing them out gives \(\delta_{\hat a,a}\delta_{\hat c,c}\). This cancellation precedes the argument that the endpoint tags coincide. Explicitly, one of the two sums is \(\sum_{p_1\sim a} M^{-1}[\hat a,p_1]=\delta_{\hat a,a}\). The other has the same form on the second pool.

### A.2. Exterior interpolation

Let \(n_0=n-4l_h-4l_i=2m_0+\ell\). For a prescribed real \(\rho\in[0,1/2]\) put \(s=\rho t\) and use
\[
 r=2\lfloor\rho\ell/2\rfloor,\qquad
 \ell_1=\lfloor\ell/2\rfloor,\quad m_1=\lfloor m_0/2\rfloor,\quad
 \ell_2=\ell-\ell_1,\quad m_2=m_0-m_1.
\]
Here \(\rho\) and \(s\) are continuous choices. The realised parameters are \(\rho_{\rm act}=r/\ell\) and \(s_{\rm act}=r/n\), with \(0\le \rho\ell-r<2\). The two exterior parts have sizes \(2m_j+\ell_j\). Each side has \(m_j+r/2\) inputs and \(m_j\) outputs there. The hole has size \(\ell_j-r\ge0\) even at the endpoint. The extra type constraints cost \(O(\log n)\) bits, by the uniform binomial estimate. Indeed the two part sizes and all relevant subset counts differ from half of their respective totals by \(O(1)\), and \(\log\binom{a}{b}=J(a,b)+O(\log(n+1))\) uniformly for \(0\le b\le a\le n\). Changes by \(O(1)\) cost \(O(\log n)\) even at an endpoint.

Use the slots, hole checks and progression-free positions of Section 3.5 with all active anchors. The tag on AE contains the first part of the first exterior input and the first anchor in each sector. BD uses the second part of the other input and the other anchors. Both tags have at most \(n/2+O(1)\) bits. After the inverse sums, C recovers the two input words in the exterior from the tags and the common hole. It recovers the outputs from the deletions. Retain every exterior completion of the specified split type for a covered flag.

In the first part put \(b_*=r/2,\ V_*=\binom{\ell_1}{b_*},\ \Delta_*=\binom{\ell_1-b_*}{b_*}\). There are \(V_*\) possible first exterior inputs \(p\) and, for each, \(\Delta_*\) second inputs \(z\). Assign distinct positive nodes \(x_p\) and \(y_z\) within each alphabet. Use \(a_0'=\lceil V_*/2\rceil\) new coordinates on AE and \(b_0'=\lceil\Delta_*/2\rceil\) on BD. A and E emit the vectors with entries \(x_p^a,x_p^{a_0'-1-a'}\), respectively, indexed from zero. B and D use \(y_z^b,y_z^{b_0'-1-b'}\).

C multiplies by the coefficient of degree \(a_0'-1\) in the Lagrange basis polynomial for \(x_p\) on the first node set, times that of degree \(b_0'-1\) for \(y_z\) on the node set conditional on \(p\). These depend only on data C has decoded. Summing over \(z\) first and then \(p\) gives \(\delta_{bb'}\delta_{aa'}\) because the degrees are at most \(\Delta_*-1,V_*-1\). The second part interchanges the two roles. This is a conditional use of central coefficient extraction as in [Dut, Theorem 1]. It includes singleton node sets. In particular E can evaluate the first node from its prediction of the first exterior word and D can evaluate the second from the other prediction. These coordinates are components of local output vectors. They do not consume an additional input wire field.

### A.3. Rates and the lower bound

Write
\[
 f=J((g-t)/2+s,s),\quad w=J(g,t-2s),\quad
 G_* =t[H_2(2\rho)+2\rho].
\]
These are the rates of the deletion count, hole count and exterior multiplicity \(G\) in Section 4. In (15) the rate of \(E_0\) is \(J(g,t)+g-t\), and the central binomial coefficient on the right has rate \(g-t+2s\). The contribution \(2s\) cancels the term \(2\rho t\) in \(G_*\). Thus
\(2f+w=J(g,t)+tH_2(2\rho)\).
The part sizes agree up to \(O(1)\), and their two interpolation roles are interchanged. Thus each output wire gains rate \(G_*/2\). The larger physical slot cost is \(m_*=\max(f,w+S)\). In the regimes used below \(m_*<1/2\), since \(f,w\le H_2(t)\) and \(S\le tB/2+o(1)\). Each physical wire still has \(1-m_*+o(1)\) bits per coordinate for progression-free positions. Split the two suffixes into intervals independently, projecting the final intervals to the required lengths.

The covered flags have rate at least \(j_h+j_i-\bar\theta+J(g,t)+g-t+o(1)\). The full flag count has rate \(H_2(t)+1-t\). The suffix demand is \(1-\bar\lambda+o(1)\) per wire, and the available rate is \(1-m_*+G_*/2+o(1)\). The coordinate cover and the two interval partitions therefore cost at most
\[
 \frac{\log b_{\rm leaf}}n\le
 \bar\theta+C_g+2[m_*-\bar\lambda-G_*/2]_++o(1),\qquad
 C_g=H_2(t)-J(g,t)+\sum_v(\delta_v-j_v).\tag{A.1}
\]
The factor \(2\) in front of the positive part charges the two interval partitions. Here \(b_{\rm leaf}\) is the branch count for one leaf including the cover and interval partitions. All error bounds are uniform over leaves for fixed \(t\). The finitely many binomial estimates cost \(O(\log n/n)\), and the progression-free set costs \(O(n^{-1/2})\). The projection onto shorter intervals is local at both endpoints.

For the baseline take just sector \(i\) of fraction \(\delta\), with no crossing digits. Let \(j=j_i\). For small \(t\), \(g>3t\), \(0\le 2s<\delta\) and \(0\le s\le t/2\), the interval correction is nonnegative before taking the positive part. Indeed if \(s\ge t/3\) then \(f\ge tJ(4/3,1/3)\), and otherwise \(w\ge tJ(3,1/3)\). Both exceed \(G_*/2\le t\log(3)/2\). Thus the displayed rate reduces to
\[
 U(g,s;t)=H_2(t)-w-2s+\delta-j+2[w-f]_+ .\tag{A.2}
\]
Let \(U_{\rm base}(t)\) be the infimum of (A.2) over these admissible parameters. The construction covers at most the product of the anchor counts times \(E_0\) flags per branch. For the baseline, each matching block after both inverse sums and interpolation is a pair of equalities on intervals. Their length product is bounded by \(L^2G/\max(D_0,W_0)^2\) up to a polynomial from splitting the exterior. Indeed the interpolated length product is at most the split multiplicity, and each remaining length fits the residual position alphabet. The split counts differ from the unsplit counts by polynomial factors. To enforce (11) exactly, subdivide the longer interval into polynomially many pieces if needed. The cap grows exponentially and the ratio to the cap is polynomial, so integer rounding of these subdivisions has zero rate cost. Thus \(\Gamma_{\mathcal B}(t)\le U_{\rm base}(t)\). For fixed parameters the reverse bound (13) with the actual anchor count replacing \(2^{b_0}\) gives the same rate (A.2) under that sharper flag cap.

In the relaxed count from (13), \(b_0/n=\delta\), \(g=1-\delta\). Substituting (15) into (13) gives the lower estimate
\[
 \Gamma_{\mathcal B}(t)\ge\inf_{\substack{t\le g\le1\\0\le s\le t/2}}
 F(g,s;t),\qquad F(g,s;t)=H_2(t)-w-2s+2[w-f]_+ .
\]
This drops \(\delta-j\) from (A.2) and enlarges the parameter set. The binomial estimates are uniform, and any sequence of nearly minimising branch parameters has a convergent subsequence in the relaxed compact domain. Hence parameters may vary across branches and sizes. If \(g\le3t\) then \(F\ge H_2(t)-4t\). Otherwise \(f_s>0,\ w_s<-2\) in the interior. On the side \(f<w\) the derivative of \(F\) is \(w_s-2-2f_s<0\), and on the other side it is \(-w_s-2>0\). Thus \(F\) is minimised at the unique root \(f=w\). Along that root its derivative in \(g\) is
\[
 \frac{-(f_s+2)w_g+(w_s+2)f_g}{f_s-w_s}<0 .
\]
Among \(g>3t\) the relaxed optimum occurs at \(g=1\). The expansion below beats the lower estimate for \(g\le3t\) at sufficiently small \(t\). The boundary \(g=1\) is used only for the lower bound. Taking \(\delta=\sqrt t\) incurs \(O(t\delta+t^2/\delta)\), using the derivative near \(g=1\) and the entropy deficit at \(1/2\). In both cases, uniformly near \(\rho=1/3\),
\[
 (f-w)/t=(3\rho-1)B+\rho\log(e/(2\rho))
 -(1-2\rho)\log(e/(1-2\rho))+O(t+\delta).
\]
The constant term at \(\rho=1/3\) is \(-1/3\). Evaluating on both sides of \(1/3\) and then expanding at \(1/3\) gives \(\rho=1/3+1/(9B)+O(B^{-2})\). Substitution using \(3w=J(g,t)+tH_2(2\rho)\) yields the common expansion
\[
 \tfrac23 tB+\left[(2\log e-H_2(2/3))/3-2/3\right]t+o(t).
\]
This proves (12). \(\square\)

### A.4. Mismatched labels in the second test

Keep the explicit slots and the actual-anchor hypothesis of Proposition 5 at matching blocks. At a fixed exterior output, let \(\mu_A\) be the least rank over \(\mathbb C\) of a matrix with diagonal one and zeros at every mismatched A,C label pair surviving the internal sum within the branch. Leave other entries free. This is a minrank constraint [GRW]. Define \(\mu_B\) similarly. Applying the first mask to the A flattening costs a factor at most \(\mu_A\) in rank, by expanding the mask into outer products and scaling rows and columns. The common A,C label makes a block direct sum. In each block the B match can be imposed on the column side alone. Thus the A and B rank-sum bounds acquire factors \(\mu_A,\mu_B\) respectively, and inequality (14) holds with \(\nu\mu_A\mu_B\) in place of \(\nu\), maximised over branches and exterior flags. For correct labels both mask ranks are one.

## Appendix B. Proof of Theorem 7 for \(B\ge16\)

Use degree ten in Section 5 with \(h=2282018\) and let \(\alpha_{10}\) denote its root. Define
\[
 a_0=1+H_2(2/3)/2,\qquad T_0=H_2(t)-a_0t,\qquad t_0=2^{-16}.
\]
Then \(t(B-.017)<T_0<tB\), by bounding \((H_2(t)-tB)/t\) between \((1-t)\log e\) and \(\log e\). Independently of the threshold in Section 3.3, stop on reaching weight \(nT_0\). Thus \(3\bar\lambda-S=T_0+O(1/n)\ge T_0\), \(S\le\bar\lambda\) and \(\bar\theta\le T_0/2+O(1/n)\). Since \(2\bar\lambda\le T_0+O(1/n)\), the common padded output of Section 3.3 again satisfies \(L'\le2L\).

### B.1. Choosing the deletion rate

Take \(\delta_i=\sqrt t\). The values of \(\delta_h\) below keep \(g>3t\). On \(1/3\le\rho\le1/2\) the difference \(f-w\) increases strictly from a negative value to \(J(g,t)/2\). At the left endpoint \(f,w\) have the same second argument and \(w\) has the larger first argument. If possible choose \(f-w=S\), and otherwise choose \(\rho=1/2\). In the former case
\[
 3(f-G_*/2)-S=J(g,t)-t[H_2(2\rho)/2+3\rho]\le T_0 .
\]
Indeed the bracket is concave with endpoint values \(a_0,3/2\). Hence \(m_*=f\le\bar\lambda+G_*/2\). In the latter case \(m_*=S\le\bar\lambda\). Thus the positive part in (A.1) vanishes at the continuous choice. Integer rounding in A.2 costs \(o(1)\) in rate. In particular, for \(\ell=6\) and \(\rho=1/2\) use \(r=2\) so both parts have integral deletions.

The cell loss satisfies
\[
 C_g/t\le-\log(g-t)+\sqrt t.
\]
To see this, integrate \(J_x(x,t)=-\log(1-t/x)\) from \(g\) to 1, using \(-\ln(1-u)\le u/(1-u)\). This bounds the exterior loss by \(t\log((1-t)/(g-t))\). For the internal terms use \(1-H_2(1/2-u)\le4u^2\) for \(|u|\le1/4\) by the second derivative. Since \(\delta_v\ge\sqrt t\), the sum is at most \(4s^2/\sqrt t\le t^{3/2}\).

### B.2. Counting every leaf

Group the leaves by \(\bar\theta/T_0\) using the following intervals with endpoints \(c,d\). Assign boundary points once and extend the last interval by the bounded overshoot divided by \(nT_0\).

| \(c\) | \(d\) | \(\delta_h\) | \(r_0\) | \(\beta\) | \(\epsilon\) |
|---:|---:|---:|---:|---:|---:|
|0|.2|\(t^{2/5}\)|\(1/3\)|0|0|
|.2|.32|.18|.393|.27|.028|
|.32|.4|.40|.437|.39|.059|
|.4|.454|.57|.465|.48|.092|
|.454|.5|.75| — |.53|.112|

For each row the total child mass
\[
 \sum_{u=0}^{10} M_u K_u^{1+\beta}
       (K_uR_u/H^3)^{\alpha_{10}+\epsilon}
\]
is at most one. It is one for the first row and is less than \(.720,.846,.766,.977\) for the four others respectively. Use the mass of each individual child, dividing the displayed type contribution by \(M_u\). The mass of a stopped leaf is \(2^{n(1+\beta)\bar\theta-(\alpha_{10}+\epsilon)W}\). The entire stopped tree has total leaf mass at most one and \(nT_0\le W\le nT_0+3\log H\). Retaining the terms of a row in this inequality gives
\[
 \sum_{\rm row} 2^{n\bar\theta}\le
 2^{n(\alpha_{10}+\epsilon-\beta c)T_0+O(1)} .
\]
No leaf is omitted in the recovered tensor. Write \(g_-=1-\delta_h-1/256\). For the last four rows
\[
 (\beta c-\epsilon)15.98+\log(g_--t_0)-1/256
\]
exceeds \(.118,.301,.363,.028\), respectively. Thus the saving pays the full cell cost of each such row. Each of those four rates is at most \(\alpha_{10}T_0\). Combining the five rows takes the maximum of their rate bounds. The first row therefore gives
\[
 U_{\rm sym}(t)=\alpha_{10}T_0+
 t[-\log(1-t^{2/5}-\sqrt t-t)+\sqrt t].\tag{B.1}
\]

### B.3. History capacity

It remains to justify the choice of \(z_h\). At \(z_h=r/2\) the rate of \(Q\) is \(q_h(s)=J(\delta_h/4+s/2,s)\) up to \(o(1)\). This increases on the relevant interval since its first argument increases and its second stays below half the first. We need \(q_h(s)>\bar\theta\). Use
\[
 y\log(e(x-y)/y)\le J(x,y)\le y\log(ex/y),
\]
obtained by bounding the integral of \(\log(x-v)\) between its endpoint values. In row one,
\[
 q_h(t/3)/t\ge [B+\log(3e(\delta_h-t)/4)]/3>.2B
\]
because \(\delta_h-t\ge t^{2/5}(1-1/256)\) and \(3e(1-1/256)/4>1\).

For the middle three rows put \(z=1-2r_0\) and
\[
 C_0=r_0\log(e(1-\delta_h)/(2r_0))-z\log(e(g_--t_0)/z).
\]
At \(\rho=r_0\), \((f-w)/t\le(3r_0-1)B+C_0<c(B-.017)\le S/t\). The slack in the strict inequality at 16 exceeds \(.463,.209,.203\), respectively, and its slope is positive. Hence \(\rho\ge r_0\). Now
\[
 q_h(r_0t)/t-dB\ge(r_0-d)B+r_0\log(e(\delta_h-t_0)/(4r_0)).
\]
This increases in \(B\) and exceeds \(.506,.292,.053\) at 16. For the last row use \(\delta_h/4>g/2\), so \(q_h(s)>f\) in the balanced case, and at the endpoint
\(q_h(t/2)/t\ge[B+\log(e(.75-t_0)/2)]/2>B/2\).
All inequalities needed for capacity are strict, so the rounding rule and the finite overshoot are absorbed at fixed density. Strict endpoint margins and continuity also allow integer densities approaching \(t_0\) from above.

### B.4. Comparison

For every admissible baseline choice \(w-2[w-f]_+\le(2f+w)/3\), \(\delta-j\ge0\), and \(J(g,t)\le H_2(t)\). Maximising \(H_2(v)+3v\) on the unit interval gives \(\log9\) at \(v=8/9\). Therefore
\[
 U_{\rm base}\ge \tfrac23H_2(t)-t\log(9)/3.
\]
A lower bound on \((U_{\rm base}-U_{\rm sym})/t\) is
\[
 (2/3-\alpha_{10})[B+(1-t_0)\log e]+\alpha_{10}a_0
 -\log(9)/3+\log(1-t_0^{2/5}-\sqrt{t_0}-t_0)-\sqrt{t_0}.
\]
This affine lower bound increases with \(B\) and exceeds \(0.02217\) at 16. At \(t_0\), \(U_{\rm sym}/t_0<10.549638\) and \(U_{\rm base}/t_0>10.571814\). We give a sufficient range. We do not locate the first crossing or compare optimal branch counts at a given finite size. This proves (16). \(\square\)

## Appendix C. Numerical certificates and reproducibility

### C.1. Numerical bounds

For (10), every exponent \(w_i\) is positive. It suffices to show that the sum at the lower endpoint exceeds one and that at the upper endpoint it is less than one. The independently certified intervals are open.

| Degree \(P\) | Width parameter \(h\) | Lower endpoint | Upper endpoint |
|---:|---:|---:|---:|
| 1 | 8192 | 0.66008154436715309 | 0.66008154436715310 |
| 2 | 46325 | 0.65913020298263211 | 0.65913020298263212 |
| 10 | 2282018 | 0.65835297070040694 | 0.65835297070040695 |

The rate audit uses rational arithmetic with outward rounding. For \(1\le x\le 2\), set \(v=(x-1)/(x+1)\). The remainder after the first 46 terms of the odd-power series for \(\ln x\) lies in \([0,2v^{93}/(93(1-v^2))]\). Scale other positive arguments into this interval by a power of two. For the reduced exponential argument in \([0,1]\), the remainder after degree 37 is bounded by \(3/38!\). In Appendix B we widen the root interval to \([0.658352970700,0.658352970701]\), use its lower endpoint for upper bounds on child masses and enclose the whole interval for the comparison. The affine bound of Section B.4 exceeds \(0.02217712113\) at \(B=16\). The audit also tests (15) on 17,081 integer instances.

### C.2. Exact small instances

The degree-one test checks (5) by the 15 possible equality patterns of its four indices at \(h=8192\). It also tests a mixed-depth \(h=4\) example, including the five-site routing and deliberately incorrect signs, switches and histories. Equality patterns compress the large test to representative inputs.

The degree-two test uses \(h=4,H=10\). This lies outside the sufficient range \(h\ge4P\), but the exact products \(K_uR_u=(10,8,6)\) all satisfy Definition 2. The test cell has \(n=32,m=11\) and a small, explicitly selected set of anchors. This cell tests the local maps, independently of the small-density allocation. It gives 1,716 flags and 27,456 flag and suffix signatures at representative full and short intervals. The contraction groups identical input multiplicities and checks all \(10^4\) digit coefficients. On a test signature the three faulty choices of reversing a sign, conflating the two histories, and copying the factors instead of assigning complementary factors yield 292, 240 and 6,568 wrong entries, respectively. The correct maps give zero errors. The tests also cover false tags in inverse summation, exterior interpolation and 3,072 rounding cases.

The separate two-depth test uses a threshold of seven bits. Its integer stopping criterion on a path of length \(D\) is
\[
 H^{3D}\ge 2^7\prod_{j=1}^D K_{i_j}R_{i_j}.
\]
The numbers of node choices are \(1,10,35\). Only type 2 stops immediately. There are 35 formal leaves at depth one and \(11\cdot46=506\) at depth two. Direct enumeration checks **541 formal leaves** and the distinct history-weighted sum
\[
 \sum_{\rm leaves}\prod_jK_{i_j}=35+(10+40)(10+40+35)=4285 .
\]
Neither number is the final branch count in (2). The code checks the multiplicities of all stopped type sequences. The coefficient test then sums the nodes of each type before contracting each distinct sequence once. It checks the projected identity of width 128 after padding to 200.

For degree ten the separate binary-form test uses eleven values in each of four dehomogenised variables. The \(11^4\) grid verifies the polynomial identities by the degree bound in each variable. The large five-party instance is justified by Theorem 6, without exhaustive generation of its matrices.

### C.3. Running the checks

The test environment used Python 3.12.4. The three audit programs and the degree-one verification use the standard library. The independent Arb cross-check in the last program uses python-flint 0.9.0. Run the following in the directory containing the five programs and the source manifest. The block runs each program twice, compares the exact standard-output bytes and prints the digest of the normal run.

```sh
set -eu
shasum -a 256 -c v0.2-sources.sha256
work=$(mktemp -d)
for file in audit_p2_recovery.py audit_recovery_rates.py \
            audit_asymmetric_crossing.py verify_asymmetric_crossing.py \
            verify_symmetric_power_crossing.py
do
    python3 -B "$file" > "$work/$file.stdout"
    python3 -BO "$file" > "$work/$file.optimised"
    cmp "$work/$file.stdout" "$work/$file.optimised"
    shasum -a 256 "$work/$file.stdout"
done
```

The two runs of every listed program agreed byte for byte. The following SHA-256 digests use raw file bytes, including final newlines. The source manifest is relative to its own directory.

```text
audit_p2_recovery.py
  source  2772c97303bc507fb76cc13bc05d1870f8a7450f3c1c04cf59dc2c7d79366e89
  stdout  9d5a42334b211f9f0f3334b39ff38ee38a42bee26981a61af6a7e3cfbab06b75
audit_recovery_rates.py
  source  a128317c70f0a9abafac657e9a86d22d220b10584eabd919be486655fba3896d
  stdout  5365920b6547290b41f24e66ab403cd82ddf0c3af8dd0d376ff205514b7c6589
audit_asymmetric_crossing.py
  source  2b594f59d6385e695f054b7ab631e181e71d4a63afb9c92b116d00dbf96ea02e
  stdout  2f109f7730f45efb5d0310185f01bb166e282972bf7c9bc7316f6bc36e8bc3aa
verify_asymmetric_crossing.py
  source  92caf2bf82f0fd3749a633fd2703fa1fd334bfa2daacdf0b350a82f0d99f98d4
  stdout  6b0ed551ae0a7e4798c6de7eff5eaa2faec94b3e717c3d7c4e23d24f1f85f3cb
verify_symmetric_power_crossing.py
  source  fb81eab9515adc85e11cc504745372030ba439e1bbe4cc7cfefa1671af69b089
  stdout  2fec3d29d94b655755bd7c7ae33167d65d55f13017d71dc0826146ace83e8fa8
```

## References

**[ABF]** A. Azimi, R. B. Bapat and M. Farrokhi Derakhshandeh Ghouchan. [Moore-Penrose inverse of incidence matrices](https://arxiv.org/pdf/2305.12929#page=3). arXiv:2305.12929, 2023. Theorem 2.3.

**[Bul]** C. Bulgaru. [Rank costs of the tensor swap and its secant loci](https://hexagonmath.org/pdf/2612.00814v2#page=1). Hexagon 2612.00814v2, 2026. Theorem 1.1.

**[CLSW]** M. Christandl, V. Lysikov, V. Steffan, A. H. Werner and F. Witteveen. [The resource theory of tensor networks](https://arxiv.org/pdf/2307.07394#page=11). arXiv:2307.07394v3, 2024. Equations (4)–(8).

**[CVZ]** M. Christandl, P. Vrana and J. Zuiddam. [Universal points in the asymptotic spectrum of tensors](https://arxiv.org/pdf/1709.07851#page=3). arXiv:1709.07851v3, 2018. Pages 3–4.

**[Diao]** Z. Diao. [The tensor spectrum of stabilizer states and the failure of cancellation](https://hexagonmath.org/pdf/2612.01744v1#page=29). Hexagon 2612.01744v1, 2026. Appendix F.3, Theorem F.1.

**[Dut]** S. Dutta, M. Fahim, F. Haddadpour, H. Jeong, V. Cadambe and P. Grover. [On the optimal recovery threshold of coded matrix multiplication](https://arxiv.org/pdf/1801.10292#page=4). arXiv:1801.10292v2, 2018. Theorem 1 and the MatDot construction.

**[GRW]** A. Golovnev, O. Regev and O. Weinstein. [The minrank of random graphs](https://arxiv.org/pdf/1607.04842#page=7). arXiv:1607.04842v2, 2017. Definition 1.

**[OAI]** OpenAI with community contributions. [Euclidean geometry in the asymptotic spectrum of tensors](https://mathcommunity.github.io/oai-math-revised/papers/Euclidean-geometry-in-the-asymptotic-spectrum-of-tensors-November-24-2026/paper.pdf#page=17). Version dated 10 December 2026. Theorem 4.1 and Corollary 6.2.

**[Peng]** X. Peng. [Restricted partition rank of products of diagonal tensors](https://hexagonmath.org/pdf/2611.01470v1#page=3). Hexagon 2611.01470v1, 2026. Corollary 2.

**[Pok]** S. Pokutta. [Exact-energy crossing decompositions and balanced fusion](https://lemmata.iol.berlin/energy-shell-crossings). Lemmata, v1, 27 November 2026. Theorems 1–2.

**[Sol]** E. Solomonik. [Bilinear algorithms](https://relate.cs.illinois.edu/course/cs598evs-f24/f/lectures/03-lecture.pdf#page=11). CS 598 EVS, Tensor Computations, University of Illinois Urbana-Champaign, Fall 2024. Slide 11.

**[YL]** K. Ye and L.-H. Lim. [Fast structured matrix computations: tensor rank and Cohn–Umans method](https://galton.uchicago.edu/~lekheng/work/struct.pdf#page=38). Foundations of Computational Mathematics 18 (2018), 45–95. Theorem 10.

**[Zho]** H. Zhou. [Asymptotic spectral geometry and the complexity of tensors](https://arxiv.org/pdf/2611.38525v3#page=104). arXiv:2611.38525v3, 2026. Lemma 6.6, pages 104–105.