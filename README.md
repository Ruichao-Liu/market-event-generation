<h1 align="center">Autoregressive Market Event Generation</h1>

<p align="center">
  <strong>Can continuous models capture shared timestamps and unchanged prices?</strong>
</p>

<p align="center">
  <a href="#results">Results</a> ·
  <a href="#sampling">Sampling</a> ·
  <a href="#discrete-events">Discrete events</a> ·
  <a href="#rollouts">Rollouts</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="docs/methods.md">Methods</a>
</p>

A quote update can change the number of contracts available at the best bid while leaving both prices unchanged. Several messages can also arrive in the same millisecond. In the test sample, **14.04%** of events shared a timestamp with the previous message. Plain Flow generated a zero time gap in only **0.57%** of its valid first draws.

How should a generator represent these exact outcomes? And when it feeds each new event back into its own history, how long can it keep producing valid trades and quotes?

We compare four autoregressive models using a year of Binance COIN-M `TRXUSD_PERP` data covering **89,144,979 trades and quote updates**. They share a causal Transformer architecture, training budget and test histories. We vary how they generate numeric fields and handle repeated values.

## Results

**Smoothed Flow raised first-draw validity from 61.31% to 97.54%** compared with plain Flow. Its median path still ended after 31 valid events. Across all four models, none of the 440 paths reached 512 events without a retry.

*From left to right, the bars show the fraction of valid first draws, mean marginal total variation (lower is better) and median events before the first failure.*

![Four models compared on validity, marginal error and uninterrupted path length](figures/overview.png)

At each of 28,160 test positions, all four models saw the same 10,240-event history and generated one candidate each. A valid draw passes checks on time, price, quantity and book state. Total variation (TV) measures distributional error across the event type and seven numeric fields. A discriminator AUC closer to 0.5 indicates that the classifier finds it harder to distinguish generated events from observed ones.

| Generator | Valid first draw ↑ | Mean TV ↓ | AUC | Median valid prefix | 512 events with retries |
|:---|:---:|:---:|:---:|:---:|:---:|
| DDPM + DDIM | 2.41% | 0.8514 | 1.0000 | 0 | 0 / 110 |
| Plain Flow | 61.31% | 0.3903 | 0.9165 | 1 | 99 / 110 |
| 20-class Flow | 81.71% | 0.2378 | 0.9235 | 6.5 | 110 / 110 |
| Smoothed Flow | **97.54%** | **0.0865** | **0.6722** | **31** | 110 / 110 |

The one-step scores include failed draws. The last column allows up to 12 proposals per event. Rejecting invalid draws changes the distribution of the accepted paths.

## Sampling

### Why does the diffusion baseline fail so often?

At high noise, the DDPM reconstruction divides by a small signal coefficient. Even a small error in predicted noise can then produce an extreme quote size. To isolate this effect, we supplied the true next-event type and compared samplers on the same 14,080 histories, including 13,172 quote updates.

For 100 deterministic DDIM steps, **99.67%** of final ask sizes fell more than eight training standard deviations from the mean. Increasing the budget to 1,000 steps and adding noise reduced the rate to **36.89%**.

*From left to right, the heatmaps show 100 steps with η = 0 and 1, then 1,000 steps with η = 0 and 1. The upper right compares final distributions. The lower panel tracks the fraction outside ±8σ.*

![DDIM ask-size trajectories and overflow rates under four sampling settings](figures/ddim_trajectories.png)

### Does Flow keep estimates in range?

Flow predicts a velocity and uses it to estimate the clean event directly. The Heun solver clips these estimates to ±6σ. We recorded the estimates **before clipping** along that same trajectory. At most one of 13,172 ask sizes exceeded ±8σ at any call. None did at the last call. An entirely unclipped solver could behave differently.

*The left panel tracks ask-size estimates over 100 model calls. The right compares the last estimate with the observed distribution. Both trajectory plots use an inverse hyperbolic sine scale on the vertical axis.*

![Ask-size estimates over 50 Heun steps and the final distribution](figures/flow_trajectories.png)

<details>
<summary><strong>Overflow rates across all seven numeric fields</strong></summary>

Each cell gives the fraction of values outside ±8σ. The number under each field is its sample size. The last two rows compare the returned Flow output with its final pre-clip estimate.

![Observed and generated overflow rates by field and sampler](figures/field_overflow.png)

</details>

## Discrete events

### What should the model do with exact zeros?

Plain Flow rarely produces a zero time gap. **20-class Flow** makes that choice explicit. It combines a zero or positive gap with ten possible actions, one trade and nine pairs of bid and ask directions. The zero-gap rate recovered to 15.56% among valid proposals. The predicted trade share across all proposals rose to 6.78%, above the observed 5.17%.

**Smoothed Flow** keeps just two classes, trade and quote. During training, each occurrence of a tied value receives a random rank within its empirical probability interval. At generation time the entire interval maps back to the same value. The zero-gap rate among valid draws was 16.22%. The trade share across all draws was 5.16%.

*Among 245,060 calibration quotes, 93.23% left the bid unchanged. From left to right, the panels show raw bid changes, midpoint ranks and randomized ranks. The shaded region maps back to zero.*

![Randomizing tied ranks fills the central gap in the transformed bid-change distribution](figures/smoothing.png)

### Can a classifier still tell real and generated events apart?

A classifier can use the failure flag to identify invalid draws. To test how much that explains, we refit the classifier on the **14,537 histories** where all three Flow variants produced valid draws. AUC was 0.7525 for plain Flow, 0.7404 for 20-class Flow and 0.6451 for smoothed Flow. Smoothing retained its advantage on this easier subset.

*The plots below use all first draws. The left panel shows TV by field. The right shows the conditional classifier's ROC curves, with chance performance on the dashed diagonal.*

![Field-level total variation and conditional discrimination on all first proposals](figures/one_step.png)

<details>
<summary><strong>Observed and generated distributions for valid first draws</strong></summary>

The top row shows elapsed time and bid and ask price changes. The bottom row shows bid size, ask size and the trade price relative to the previous bid, measured in units of the previous spread. The plot limits omit the tails for readability. The TV calculation includes both tails and a separate failure bin.

![Six marginal distributions with logarithmic probability axes](figures/marginals.png)

</details>

## Rollouts

### What happens when the model consumes its own output?

Each accepted event updates the clock and book before the next draw. The example uses the first path from the middle test date, 3 September 2024 UTC. The DDPM sampler exhausted all 12 attempts on the first event, so its panel shows only the observed path.

*The top row shows DDPM (left) and plain Flow (right). The bottom row shows 20-class Flow (left) and smoothed Flow (right). Navy lines trace observed prices. Solid lines mark bids, dashed lines mark asks and dots mark trades. Axis ranges vary by panel.*

![Observed and generated bid, ask and trade prices from one shared starting history](figures/examples.png)

### How long do paths survive?

With retries, both 20-class and smoothed Flow completed all 110 paths. Smoothed Flow came closest to the observed median elapsed time for 512 events (147.80 s versus 142.35 s). On the 99 paths completed by all three Flow variants, **20-class Flow** had the smallest terminal spread error at 0.455 ticks.

*From left to right, the panels show survival without retries, survival with up to 12 attempts per event and spread Wasserstein distance on paths reached by all three Flow variants at each horizon.*

![Path survival and matched spread error through 512 generated events](figures/survival.png)

The best one-step fit and the smallest terminal spread error came from different models. The [methods note](docs/methods.md) describes the matching rules, day-level uncertainty and an example of a valid trade far outside the quoted spread.

## Quick start

Use Python 3.10 for the reference environment. Run commands from the repository root. The offline tests exercise all four training paths on generated fixtures.

```bash
git clone https://github.com/Ruichao-Liu/market-event-generation.git
cd market-event-generation
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e . -c constraints.txt
python -m unittest discover -s tests -v
```

Run the complete CPU experiment in a fresh checkout with internet access and at least 5 GB of free working space beyond the Python environment.

```bash
python -m marketgen reproduce --jobs 2 --workers 4
```

The command downloads the data, trains and evaluates all four models, and verifies the results. New charts go to `reports/cm_four/figures/`. The [reference figures](figures/) remain unchanged.

## Scope and data

- The [public archives](https://github.com/binance/binance-public-data) cover 1 October 2023 through 30 September 2024 UTC. The [manifest](configs/cm_sources.csv) pins the downloads and checksums.
- The feed contains individual trades and the best bid and ask for one perpetual contract. Millisecond timestamps leave the order of some messages ambiguous. Individual queue positions and deeper book levels are unobserved.
- Each generator sees 4,194,304 sampled targets across 256 training dates. Windows can overlap. Validation and test each cover the next 55 days in chronological order.
- The comparison uses one training seed. The test period was inspected during earlier development. Results measure event distributions and path consistency on this instrument.

## Repository guide

| Location | Contents |
|:--|:--|
| [src/marketgen/](src/marketgen/) | Data checks, event construction, training, sampling, evaluation and plotting |
| [configs/](configs/) | Experiment settings and checksums for 25 archives |
| [tests/](tests/) | Offline tests for the data pipeline, models, samplers and metrics |
| [figures/](figures/) | Nine charts from the reference run |
| [docs/methods.md](docs/methods.md) | Event schema, model definitions, scoring and interpretation |
