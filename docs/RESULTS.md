# Results log

Numbers are on the test split. Baseline is the first real run of the adaptive method,
before any of the fixes below: one global margin, no routing around the fallback, no
in-scan guard.

| | mean ms | mean pages | violation | regret |
| --- | --- | --- | --- | --- |
| baseline | 40.2 | 15,405 | 3.5% | 34.9 |
| routing around the fallback early | 15.8 | 5,097 | 2.8% | 10.5 |
| margins split by selectivity | 14.4 | 4,638 | 2.7% | 9.2 |
| margins split by selectivity and predicted difficulty | 15.4 | 5,148 | 2.3% | 10.1 |
| filtering inside the scan (in-scan guard) | 15.9 | 4,760 | 2.7% | 11.4 |
| dropping the now-pointless row-difficulty split | 15.5 | 4,719 | 2.7% | 11.0 |
| current | 15.8 | 4,877 | 2.3% | 11.4 |

The last row and the one above it are the same configuration measured on different runs;
repeated runs land within two or three percent of each other from cache state alone, not
code changes.

## Routing around the fallback before the cursor opens

At low selectivity the exact pre-filter scan is already cheap, so an HNSW attempt that
is going to fail can only approach that cost, never beat it. The fix compares the
model's predicted page cost against a few live samples of the pre-filter plan's real
cost, taken before touching HNSW at all, and skips straight to the fallback when the
prediction already loses. This was the single biggest lever: latency and regret both
fell by about 70%, pages by two thirds. The worst cell, 1% selectivity with negative
correlation, went from 69ms to 4.4ms.

## Margins per selectivity, then per predicted difficulty

One margin picked to be best on average gets pulled around by whichever selectivity has
the most queries in it. Splitting the margin search by selectivity first, then by a
quartile of the model's own predicted cost within that selectivity, let the hard cells
get their own answer. The selectivity split alone cut another 9% off latency. Within
that, the counter-intuitive result was at 50% selectivity with negative correlation: the
simulator picked a *looser* budget there, not a tighter one, because giving the HNSW
search more room let more queries finish on the index outright instead of walking partway
and still paying full fallback price afterward. The predicted-difficulty split on top of
that cut violation rate by 12 to 62% across every combination tested, for roughly flat
latency.

Two smaller ideas on the same calibration step didn't earn a place. Picking the margin to
minimize p95 latency instead of the mean barely changed anything, since the margin grid
is too coarse in the region that would matter. Letting the calibrator choose between two
fallback plans, the exact pre-filter scan or pgvector's own relaxed-order index scan,
helped one bucket by under a percent, which is inside the noise floor for that bucket's
sample size. Neither shipped.

## Filtering inside the scan

The cursor used to pull every candidate HNSW offered, valid or not, and check the filter
afterward in PL/pgSQL. Moving that check into the query's own WHERE clause, through a
function the planner inlines directly into the scan, means invalid rows never travel
back to PL/pgSQL at all, and for the main method the same check also carries the page
budget, so a hopeless query can be caught mid-fetch instead of only between batches. The
idea is adapted from a teammate's separate implementation of the same filtered-HNSW
problem, built for a tag-array filter rather than this project's numeric one.

The net effect on pages and latency is mixed rather than a clean win: mean pages dropped
7.5%, but latency and regret both crept up a few percent. The cause isn't that the index
scan suddenly got more aggressive about searching; the setting that controls that was
already on before and after the change. It comes down to how a "batch" is measured: a
batch used to mean 50 raw fetches, which is cheap to reach no matter how many of them
were valid. Now it means 50 valid fetches, which at low selectivity under negative
correlation can take thousands of raw candidates to assemble. The page-cost label is read
at batch boundaries, and those boundaries now sit further apart in underlying work at low
selectivity, so the label can overshoot the true recall-reaching point by more than it
used to. The no-bailout ablation shows this cleanly: with nothing to bail from, it only
gets the upside of finishing in fewer, more meaningful batches, and its latency and pages
both dropped by roughly 40%.

The same change also quietly broke the row-count model's reason for existing. Rows
fetched used to carry the correlation signal by accident: a query that burns through
fifty raw fetches to find ten valid rows is a negative-correlation query, and that is
exactly what made the row count predictable before. Once invalid rows stop being fetched
at all, the count collapses toward the batch size no matter how hard the query is, and
the model built on it went from a Spearman correlation of 0.85 to 0.06, effectively
nothing. The page-cost model was untouched by this, still around 0.85, since page cost
still carries the difficulty signal that row count lost.

With the row label now flat, splitting it into predicted-difficulty quartiles for
calibration, same as the page budget, was carving up noise instead of signal. One of the
quartile boundaries in the saved calibration turned out to have zero width, meaning that
bucket could never actually be reached. Turning the split off for the row axis only
(keeping it for pages, which still has real variance) was a wash on validation but more
robust against a future retrain landing on a worse split by chance, and shaved a little
more off the real numbers.

## One number or two

The budget and the row cap were doing two different jobs: the budget said when to give
up on the index and fall back to an exact scan, the cap said how many rows past the first
match to look at before trusting the ranking, since HNSW's fetch order isn't quite true
distance order. But with the row count no longer telling the model anything about query
difficulty, the cap's job had effectively become "fetch one batch, always," the same
place a teammate's separate implementation of this problem had arrived at independently,
with one number from the start.

Rather than assume that meant the cap could simply be dropped, it was removed and tested
directly. `adaptive_vector_search` lost two parameters, and the stop rule became a flat
"enough rows have been fetched." The result was worse everywhere: latency up about 10%,
pages up 12%, regret up 14%, violation rate up from 2.7% to 3.5%. The no-bailout ablation
makes the reason plain: its violation rate jumped from 3.7% to 10.9%, because a flat stop
rule has no room for the gap between HNSW's fetch order and the true nearest order, and
the calibrated cap had been quietly buying that gap back. The two-number contract earns
its complexity. Reverted.

## Pages budget versus a row-count budget

A page budget was compared against a row-count budget, the closest available
distance-computation proxy since pgvector does not expose one directly. Rows won or tied
in every selectivity and correlation combination tested, by as much as 34% at the hardest
one. In this particular table a row count is a close stand-in for a page count: every row
is the same size and nothing gets pushed to TOAST storage, so the usual argument against
row counts as a cost proxy does not carry much weight here. Worth stating plainly as a
mixed result rather than a point in the page budget's favor.

## Still open

Whether the probe's first batch and the main call's first batch, paid for twice right
now, are worth collapsing into a single fetch. And how much of the method's per-page cost
over the plain pre-filter scan is batch-loop overhead versus real page I/O, which would
need a targeted comparison rather than a guess.
