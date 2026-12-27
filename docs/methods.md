# Experimental design

[Project home](../README.md) · [Reference configuration](../configs/four.json)

## What makes the next event hard to generate?

Two consecutive messages can share a timestamp. A quote can change the size available at the best bid while leaving both prices unchanged. How can a continuous model assign enough probability to these exact outcomes and still capture the range of possible delays and price moves?

We compare four ways to generate the next message from the current book and the event history. Each model first samples an event class, then draws the numeric fields active for that class. During a rollout, each accepted message updates the state used to predict the next one. This lets us test both the quality of a single proposal and how long the model can continue without an invalid draw.

## Data and ordering

We use Binance COIN-M `TRXUSD_PERP`. The quote stream records changes in the best bid and offer (BBO). The trade stream contains individual prints. All quantities are in contracts. One tick equals USD 0.00001. The native timestamp precision is one millisecond. We store times as integer nanoseconds from UTC midnight so that repeated time increments stay exact.

| Dates, inclusive (UTC) | Role | Days | Modeled events |
|:--|:--|--:|--:|
| 2023-10-01 through 2024-06-12 | Train | 256 | 61,078,748 |
| 2024-06-13 through 2024-08-06 | Validate | 55 | 14,780,892 |
| 2024-08-07 through 2024-09-30 | Test | 55 | 13,285,339 |
| **Total** | | **366** | **89,144,979** |

**Ordering is a modeling assumption.** Records are ordered by timestamp and then by their stream-specific IDs. When the two streams share a millisecond, trades precede quotes. This makes a trade depend only on strictly earlier quote timestamps. About 93.39% of trades share a timestamp with a quote. The original within-millisecond ordering therefore remains uncertain.

The input has 84,267,433 quote updates and 4,877,949 trades. Each day's first quote initializes the book. We drop 35 trades without a prior quote and two updates that leave the book unchanged. Five trade-ID gaps on 2023-12-11 also occur in the independent daily archive. We split windows at those boundaries and never synthesize missing records. Both streams have records in all 8,784 hours.

[Data assembly](../src/marketgen/prepare.py) · [Integrity checks](../src/marketgen/audit.py) · [Archive pins](../configs/cm_sources.csv)

## From book state to event

Each event contributes a 14-dimensional history feature vector. It combines event type, transformed time and price changes, depth changes, trade location and size, spread, displayed quantities, imbalance and a cyclic UTC clock. The model consumes a post-event state at position $i$ and predicts the event at $i+1$.

A two-layer causal Transformer uses width 64 and four heads per layer. The two attention spans are 64 and 10,177 events. Together they give a 10,240-event receptive field at inference. Optimization uses windows of 256 targets. The model learns two tasks jointly, cross-entropy for event class and mean squared error over active continuous fields. An adaptive layer normalization head conditions on the class, the history embedding and the denoising time. Training supplies the observed class. Generation samples it.

| Active for | Numeric target | Decoding |
|:--|:--|:--|
| Every event | Elapsed time in seconds | Round to the nearest millisecond |
| Quote | Two percentage changes in bid and ask | Convert to increments in whole ticks |
| Quote | Two new displayed quantities divided by ADV | Restore contract counts and replace displayed sizes |
| Trade | Trade price minus old bid, divided by old spread | Convert to a tick offset from the old bid |
| Trade | Trade quantity divided by ADV | Restore contract count |

ADV is mean daily volume on training dates, approximately 303,918 contracts. Trades advance the clock and record a print. The book changes only when a quote update arrives. This observation model has no information about individual cancellations, queue position or deeper price levels.

[History features](../src/marketgen/market.py) · [Encoder and losses](../src/marketgen/network.py) · [Transform and inverse](../src/marketgen/codec.py)

## Four variants

### 1. Noise prediction and DDIM sampling

The DDPM head predicts added noise on a 1,000-step cosine schedule. The implied clean estimate is

$$
\hat{x}_0 = \frac{x_t-\sqrt{1-\bar\alpha_t}\,\hat\epsilon}{\sqrt{\bar\alpha_t}}.
$$

At high noise, the denominator amplifies prediction errors. Our main DDIM setting uses 100 deterministic steps. A separate diagnostic varies the step count and stochasticity with the same initial Gaussian draws, real histories and true next-event classes.

Of the 14,080 histories in this diagnostic, 13,172 have a quote as the next event. We measure how often the final ask size falls more than eight training standard deviations from its mean.

| DDIM steps | Noise parameter η | Ask-size overflow rate |
|--:|--:|--:|
| 100 | 0 | 99.67% |
| 100 | 1 | 99.64% |
| 1,000 | 0 | 64.35% |
| 1,000 | 1 | 36.89% |

More sampling steps reduced the error, but even the best of these four settings produced extreme ask sizes for over a third of the quotes. This motivates a parameterization that avoids division by a small signal coefficient.

### 2. Plain Flow

Interpolate from noise $\epsilon$ to data $x$ along $x_t=(1-t)\epsilon+tx$. Learn the velocity $v=x-\epsilon$. The corresponding clean estimate is $x_t+(1-t)\hat v$. The [solver](../src/marketgen/solver.py) uses a geometric noise grid from 80 to 0.002 with $t=1/(1+\sigma)$ and 50 Heun steps, two evaluations per step.

The solver clips estimates at ±6 standardized units. That alone forces the post-clip eight-sigma overflow rate to zero. The recorded pre-clip estimates also stay close to the central mass along this trajectory. They do not establish how an entirely unclipped solver would behave.

### 3. Explicit 20-class decomposition

In the test sample, 14.04% of observed messages arrived in the same millisecond as the preceding message. Only 0.57% of valid first draws from plain Flow had this property. To model these ties explicitly, the class head predicts a zero or positive time gap together with one of ten actions. A trade is one action. The nine quote actions pair each bid direction (down, unchanged or up) with each ask direction.

$$
K=2\left(1+3_{\text{bid directions}}\times3_{\text{ask directions}}\right)=20.
$$

For instance, an immediate size-only change has zero elapsed time and zero price movement on both sides. The model generates only two sizes. Nonzero movements use the sampled sign and a magnitude of at least one tick.

This reduced mean total variation (TV) from 0.3903 to 0.2378. The zero-gap rate among valid first draws rose to 15.56%. Across all first draws, however, the trade share error rose from 0.18 to 1.61 percentage points.

### 4. Atom smoothing

Can the model handle ties without adding more classes? In the training calibration sample, 93.23% of the 245,060 quotes have an unchanged bid. A deterministic quantile transform maps these ties to a single score, leaving the concentration intact.

For the empirical CDF $F$ of each active field, draw a randomized rank and map it to a Gaussian coordinate.

$$
u\sim\mathrm{Uniform}\big(F(x^-),F(x)\big),\qquad z=\Phi^{-1}(u).
$$

A generated score maps back through the Gaussian CDF and the empirical inverse CDF. Scores between approximately −1.84 and 1.81 decode to a zero bid change. The two-class head is retained. The empirical inverse limits extrapolation outside the support of the calibration sample.

## Evaluation and uncertainty

**Matched single draws.** Each validation and test date contributes two blocks of 256 targets, at the quarter and three-quarter points of the admissible region of the longest segment. Every candidate uses the real preceding context. A failure can be a nonfinite proposal, a negative gap, an invalid price or quantity, an unchanged quote, or a day boundary. A structurally valid print can still lie far outside the spread.

**Marginal TV.** The type score is the absolute difference in trade share over all first draws. The seven numeric targets use their applicable event subsets on each side, training-derived bins and an explicit invalid bin. Exact zeros receive separate bins, as do trade locations 0, 0.5 and 1. Each of the eight scores receives equal weight.

$$
\mathrm{TV}(P,Q)=\tfrac{1}{2}\sum_b |P_b-Q_b|.
$$

**Conditional discrimination.** A GRU reads the previous 32 observed events and one candidate. Models are fitted separately for eight epochs on validation dates and scored on test dates. Generated candidates are positive. The first-draw protocol exposes a failure indicator. The common-valid analysis refits the discriminator on contexts where all three Flow draws pass the checks. This selection removes many difficult histories.

| Flow variant | Common-valid mean TV | Common-valid AUC |
|:--|--:|--:|
| Plain | 0.1606 | 0.7525 |
| 20-class | 0.1461 | 0.7404 |
| Smoothed | 0.1035 | 0.6451 |

**Date uncertainty.** The same 2,000 bootstrap samples of whole UTC days are used across variants. The paired 95% interval for the change in mean TV from plain Flow to smoothed Flow is [−0.3172, −0.2785] on all proposals and [−0.0672, −0.0432] on common-valid histories. These intervals condition on the fitted models. They do not capture uncertainty from training seeds or instrument selection.

**Rollouts.** One midpoint origin per test day, two draws per origin and 512 events per draw give 110 paths per model. The strict path ends at the first failed proposal. The retry policy allows up to 12 total draws per event and stops immediately at the UTC boundary. At each horizon the spread metric is the one-dimensional Wasserstein distance between observed and generated spread distributions, measured in ticks, on paths surviving across all three Flow models. The matched set changes with the horizon.

### Path survival and spread error

The left panel shows the fraction of paths that reach each horizon on first draws alone. The center panel allows up to 12 attempts per event. The right panel shows spread error in ticks on paths that all three Flow variants reached with retries.

![Path survival with and without resampling, with matched spread distance at increasing horizons](../figures/survival.png)

On 3 September 2024, the [first path from the 20-class model](../README.md#rollouts) reached a maximum spread of 6 ticks versus 8 observed. Its 512 events spanned 141.25 seconds, compared with 84.70 seconds in the observed sequence. From the same history, the smoothed model generated 512 events spanning 76.37 seconds, including a trade 48 ticks above the ask. A path can closely match elapsed time while producing an implausible trade price.

[Scoring implementation](../src/marketgen/metrics.py) · [Rollout engine](../src/marketgen/rollout.py) · [Classifier](../src/marketgen/discriminator.py)

## What the experiment establishes

Both ways of handling ties improved next-event validity and marginal fit over plain Flow. Smoothed Flow had the lowest mean TV and the longest median uninterrupted path at 31 events. No model completed a 512-event path on first draws alone. These results cover one instrument and one training seed.
