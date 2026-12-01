# design.md

## What the two tables have to do

Three jobs, one geometry, cosine only. Magnitude is unusable, so all of it sits
in direction. A component shared by every stock vector is not waste: with
the stock fixed it ranks investors by how far each points at that direction,
which is the "who buys this sort of thing at all" term Test 1 rewards — and it
cancels in Test 2's crossed comparison, so it is free there.

## Data and cutoffs

Holdings: every row with `filing_date` before 2 March 2026 — all four 2025
quarter-ends (the latest filing date in the file is 27 February 2026).

Outside data, from EDGAR only: each company's SEC industry code and its
business narrative, taken from the latest 10-K or 20-F for an established
company or a 2025 listing, and from the last pre-listing S-1/A or F-1/A for a
2026 listing. Cutoffs are enforced in code and verified: no 2026 listing uses a
filing dated on or after its listing date, nothing else one dated on or after
2 March 2026. The narrative is encoded with `BAAI/bge-base-en-v1.5` at the
pinned revision, CLS-pooled over up to eight 512-token windows and averaged, so
a company is its whole business section, not its first paragraph.
`external.parquet` holds the codes, the prose and those vectors.

## Investors, and stocks that are held

Investors and the 133 stocks with reported positions are factorised together by
weighted implicit-feedback ALS: minimise Σ (1+αc)(p − x·y)² + λ(‖x‖²+‖y‖²),
p = 1 where a position was reported. The confidence c sums the four quarters,
halving each step back in time, and scales a position by its weight in that
investor's own book — a 5% stake is stronger evidence than a 0.1% one; dropping
that costs 0.026 of Test 1 and 0.052 of Test 2. ALS is identified only up to a
rotation, so five runs from different seeds are rotated onto the first by
Procrustes and averaged, which removes most of the run-to-run noise. Each
vector's alignment with the common direction is then set explicitly — investors
tilted away from the market average, stocks towards their own popularity —
worth 0.018 on Test 3.

## Companies with no holdings

Sixty-four of the 197 have never been reported held: the 44 listings from 2026
and 20 from 2025. Each gets two blends of the companies that do have factors,
mixed half and half. The **sector blend** is a softmax-weighted average of the
eight most similar companies — encoder cosine plus a bonus for sharing an SEC
industry code at four, three or two digits. The **recent-listing blend** is the
same over the 2025 listings alone, and matters more than anything else: without
it Test 1
falls from 0.84 to 0.75, because the investors who buy a new issue are a
different crowd from the ones who hold the market, and a vector aimed at the
average stock actually ranks them *backwards* (with no content at all, Test 1
scores 0.33). A signed kernel-ridge map from text to factors is mixed in at 20%;
non-negative blends give near-identical vectors to companies with the same eight
neighbours — common among clinical-stage biotechs — and that ties Test 2. Held
stocks keep their own factors, shrunk towards their content vector by n/(n+12)
in the number of holders.

## How the choices were tested

Two back-tests. Three *forward folds* each fix one decision date, use only
holdings filed before it, and score the listings that came after at the first
quarter-end on or after each — the shape of the real test; honest about time
but thin, since only the December window has earlier listings to lean on.
*Leave-one-listing-out* keeps the clock at the real decision date and deletes
one 2025 listing from the holdings file entirely, making it as cold as a 2026
listing: 22 listings, 230 pairs. In both, the 2025 listings are described by
their pre-listing prospectus, never the 10-K they filed later. Submitted
settings score 0.84 / 0.69 / 0.68 leave-one-out and 0.72 / 0.74 forward.
Leave-one-out is optimistic — quarters after a listing are still in the fit —
so it ranks choices rather than predicts.

## Sixteen dimensions

Everything above was rerun at ranks 2, 4, 6, 8, 12 and 16. The mean of the
three scores climbs throughout — 0.61, 0.64, 0.66, 0.71, 0.72, 0.73 — the gain
from 12 to 16 being about the size of the ALS seed noise. Sixteen is the budget
and the curve gives no reason to spend less.

## What it does not do

The held set has no space or defence company, so SpaceX falls back on generic
technology neighbours. And holdings are a quarter-end snapshot, so a listing
bought and sold inside a quarter never appears as a positive.
