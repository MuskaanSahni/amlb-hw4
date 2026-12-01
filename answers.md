# answers.md

## 1. AUC, ranks, and a statistic that is not based on ranks

AUC is the probability that a random positive outscores a random negative, ties
counting half: an average over pairwise comparisons of cosines. Any strictly
increasing transformation of every score leaves each comparison unchanged, so
only the ordering survives. A non-rank alternative is the standardised gap —
mean cosine of holders minus mean cosine of non-holders, over the pooled
standard deviation. It says how far apart the groups sit, which AUC hides:
separation by 0.001 still scores 1.0. It misleads when cosines are skewed or a
few investors sit far out, and across listings with different spreads.

## 2. The objective, missing holdings, and sixteen dimensions

I minimised a weighted implicit-feedback squared error,

  Σ_{i,s} (1 + α·c_is)(p_is − x_i·y_s)² + λ(Σ‖x_i‖² + Σ‖y_s‖²),   p_is = 1{c_is > 0},

where c_is sums investor i's position in stock s over the four 2025 quarters,
discounted by the quarter's age and scaled by the position's weight in that
investor's book and by the stock's inverse document frequency. A missing holding
is not unknown: it enters as p = 0 at the lowest confidence, so absence is weak
negative evidence. Sixteen dimensions cannot carry small themes — rare sectors
are absorbed by neighbours, and one direction goes on investor breadth.

## 3. If every stock had the same vector

Test 1 could still do well. One stock vector means cos(i,s) orders investors
identically for every listing — a single global ranking of investors. If holding
a new listing is mostly an investor trait (breadth, mandate, appetite for new
issues), that ranking alone beats chance comfortably; in my own back-tests that
direction carries much of Test 1. Test 2 would score exactly 0.5:
cos(i,A) = cos(i,B) and cos(j,A) = cos(j,B), so the two sides of every
comparison are equal and every comparison is a tie. A high Test 1 score
therefore need not demonstrate any company-specific matching at all.

## 4. Two other decisions these vectors could serve

**Secondary placements and block trades.** The question is again which investor
suits which company, so the same cosine ranks who could take a line of stock off
a seller. First I would want evidence that similarity predicts *new* buying at
size, plus capacity data: position sizes relative to fund assets.

**Peer selection for valuation.** Stocks close together share an owner base, so
they form a comparables set revealed by the market rather than asserted by a
sector code. I would check it against analyst peer groups and against the
co-movement of returns before letting it inform a price.

## 5. Why a reported position need not reflect interest

First, a 13F is a quarter-end snapshot of long US-listed positions only: a stock
bought and sold inside the quarter never appears, and a position may be index
replication, a hedge or collateral rather than a view. Second, the filer is an
aggregate — many sub-advisers and strategies file as one entity, and holdings can
be withheld under confidential treatment — so absence is not disinterest.

Better evidence: syndicate allocation and order-book records, or monthly N-PORT
fund holdings, which show entry and exit inside a quarter and attribute
positions to individual funds rather than the filing entity.

## 6. If every bank used tools like this

The edge would erode. A tool everyone has is table stakes, and the advantage
moves to proprietary inputs — allocation history, order books, what investors
actually said on the last roadshow — and to execution. Three things change.
Obvious-fit investors get called by everyone, so their screening costs rise and
response rates fall, while investors the data misses go uncontacted. Shareholder
registers converge: companies in a sector end up with the same owners and more
correlated flows. And the models are trained on the 13F holdings that earlier
targeting produced, so their recommendations become self-confirming.
