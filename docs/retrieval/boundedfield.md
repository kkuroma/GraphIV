# BoundedField

BoundedField is GraphIV's retriever and reranker: LLM-free, citation-aware, and tunable per task. As human researchers use citations to curate a literature list, BoundedField does the same. It takes the papers most similar to a question as the core, expands the pool with their citations, and scores each candidate as a product of bounded citation-walk terms whose exponents are fitted per task. It needs no LLM, its scoring runs entirely on the CPU, and it works over any off-the-shelf embedding model.

P.S. I named it after Fate/Type-Moon's bounded field, a ward drawn around a territory. The retrieval similarly draws the bounds of a research field around a question, bounding each term in $[0, 1]$.

The code is [`src/retrieve/`](../../src/retrieve/README.md), and the recipes and results are in [**recipes**](recipes.md) and [**results**](results.md).

## The Pool and the Core

> **Definition (pool, core).** Let $q$ be the question's embedding, $t$ the date the corpus is capped at, and $\cos(q, p)$ the cosine between $q$ and paper $p$'s embedding. The retriever takes the $5{,}000$ papers dated on or before $t$ with the highest $\cos(q, p)$. The **core** is the top $200$ of them, and expanding the list by one citation hop to and from the core gives the **pool** $P$.

An expander only adds papers and never removes any, and each hop keeps at most 20,000 papers. A paper that is neither among the 5,000 nearest nor one hop from the core can never be ranked, which sets the ceiling of every recipe.

## Walking the Citation Graph

> **Definition (adjacency, core weights, recency).** Let $A \in \{0,1\}^{|P| \times |P|}$ be the citation graph on the pool, where $A_{ij} = 1$ if paper $j$ cites paper $i$, and $c \in \mathbb{R}^{|P|}$ the core's cosines, zero elsewhere, normalized to sum to one. A paper aged $a_p$ years at the cap has recency $r_p = 1 / (1 + a_p)$.

Multiplying by $A$ walks one hop back in time and by $A^\top$ one hop forward, so walking the graph is just matrix products. Each walk gives a raw term $u_\tau \in \mathbb{R}_{\geq 0}^{|P|}$:

$$
\begin{aligned}
u_{\text{anc}} &= A c, & u_{\text{fro}} &= A^\top c, & u_{\text{cocite}} &= (A A^\top c) \odot r, \\
u_{\text{anc2}} &= A^2 c, & u_{\text{fro2}} &= (A^\top)^2 c, & u_{\text{couple}} &= (A^\top A c) \odot r.
\end{aligned}
$$

| Term | What It Walks |
| --- | --- |
| `anc` | What the core cites |
| `fro` | What cites the core |
| `anc2`, `fro2` | The same, one step further back or forward |
| `cocite` | What the core's citers also cite, weighted by recency (co-citation, Small 1973) |
| `couple` | What cites the same papers the core cites, weighted by recency (bibliographic coupling, Kessler 1963) |

We write $W$ for these six walks.

## Other Terms

BoundedField also scores the cosine $u_{\text{cos}}$, the recency $u_{\text{rec}} = r$, and the question's BM25 within the pool $u_{\text{bm25}}$. As $u_{\text{anc}}$ and $u_{\text{fro}}$ are zero beyond the core's direct neighbors, two decay terms let farther papers score:

> **Definition (decay).** Let $d^{\leftarrow}(p)$ and $d^{\rightarrow}(p)$ be the fewest hops from the core to $p$ walking $A$ and $A^\top$, up to $4$. Then $u_{\text{anc\_decay},p} = \delta^{d^{\leftarrow}(p)}$ and $u_{\text{fro\_decay},p} = \delta^{d^{\rightarrow}(p)}$ with $\delta = 0.5$, and the term is zero beyond.

> **Definition (hub).** The hub term counts a paper's citations across all of GraphIV, not only within the pool, $u_{\text{hub},p} = \sum_{j : t_j \leq t} \tilde{A}_{pj}$ for the full graph $\tilde{A}$, cap $t$ and paper dates $t_j$, excluding the case's anchors.

## Bounding the Terms

The raw terms can't be compared across queries. A walk grows with the size of the pool and the core, and a few landmark papers sit orders of magnitude above the rest. Every raw term $u_\tau$ is therefore mapped to a bounded term $x_\tau \in [0,1]^{|P|}$, with a per-query normalization $N$ and, for the walks and hub, a compression $C_\lambda$:

$$
N(v) = \frac{\max(v,0)}{\max_i \max(v_i,0)}, \qquad C_\lambda(v) = N\bigl(\log(1 + \lambda\,N(v))\bigr), \qquad \lambda = 100
$$

$$
x_\tau =
\begin{cases}
C_\lambda(u_\tau) & \tau \in W \cup \{\text{hub}\}, \\
u_\tau & \tau \in \{\text{anc\_decay}, \text{fro\_decay}\}, \\
N(u_\tau) & \text{otherwise}.
\end{cases}
$$

$N$ ignores scale, $N(\alpha v) = N(v)$ for $\alpha > 0$, so a bounded term only says how the papers of one pool compare with each other. $C_\lambda$ keeps order and zeros and maps the top paper to 1, but lifts a paper at 1% of the top from 0.01 to $\log 2 / \log 101 \approx 0.15$, so $\lambda$ sets how far below the top a term still tells papers apart.

## The Score

The bounded terms are combined as a product of bounded factors:

$$
\mathrm{score}(p) = \frac{\prod_{\tau \in T} \left(1 + x_{\tau,p}\right)^{w_\tau}}{\left(1 + x_{\text{hub},p}\right)^{w_{\text{hub}}}}, \qquad
\log \mathrm{score}(p) = \sum_{\tau \in T} w_\tau \,\phi_{\tau,p} - w_{\text{hub}}\, \phi_{\text{hub},p}
$$

where $T$ is every term but hub, $w_\tau \geq 0$, and $\phi_{\tau,p} = \log(1 + x_{\tau,p})$. This makes BoundedField a linear ranking function over fixed, bounded features. Since $x_\tau \in [0, 1]$, each factor lies on $[1, 2^{w_\tau}]$, which gives the three properties the whole design rests on:

1. A missing term is ignored, so a paper too new to be cited, with $x_{\text{anc}} = 0$, keeps whatever its cosine and recency earn rather than being excluded.
2. $w_\tau = 0$ makes its factor exactly 1, so dropping a term is an edit to a recipe and needs no new pool.
3. No term can move a paper by more than a factor of $2^{w_\tau}$, so the exponent is the term's influence.

## Limitations

- A paper too new to be cited scores zero on `anc`, `anc2`, `cocite`, and `hub`, so BoundedField can't surface it through citations. `trace_lineages`'s two-year search covers that case.
- The pool stops at the first retrieval plus one citation hop, since two hops greatly increase both the pool and its noise.
- The terms are classic bibliometrics, co-citation and coupling included. What BoundedField adds is combining them as a bounded product with per-task exponents, and the measurements behind them.
