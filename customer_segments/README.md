# Customer segments

A reading app sells episodes. Which paying readers are loyal, and which are slipping away?

The data is made up by `make_data.py`: weekly reading and payments for about 18,000 readers.

## Approach

Payments alone miss a reader who opens the app every day but has stopped buying, so each reader gets two scores.

1. **Reading score**: how recently they read, on how many days, and how many episodes.
2. **Paying score**: how recently they paid, how often, and how much.
3. Each part is worth 1 to 4 points by quartile, so both scores run from 3 to 12.
4. **K-means** groups the paying readers on the two scores. The error stops falling quickly after four groups, so there are four grades. Readers who never paid are kept as a fifth.
5. The last three months are held back, to see whether the grades say anything about the future.

## Results

| Grade | Readers | Paid again | Share of later payments |
|---|---|---|---|
| Loyal | 855 | 81% | 54% |
| Nearly loyal | 820 | 51% | 22% |
| At risk | 889 | 34% | 10% |
| Gone | 624 | 6% | 1% |

![Reading and paying scores, and share of later payments by grade](segments.png)

The remaining 13% came from readers who had never paid before.

What I would do with each grade: thank the loyal ones with early access, offer the nearly loyal a bundle, remind those at risk about a series they left unfinished, and spend nothing on those who are gone.

## What I changed from my first version

- Reading was counted only in weeks when a reader also paid, which hid the readers I was looking for. It now counts every week.
- The grades were never tested. They are now checked against three later months.

## Limits

The grades describe readers and do not prove that an offer would work. That needs a test with a group that gets no offer. The cut-off points should also be refreshed as habits change.
