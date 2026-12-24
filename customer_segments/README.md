# Customer segments

Groups the customers of an online gift shop by how recently, how often and how much they bought, then checks what each group did next.

## Approach

Each of the 3,360 customers gets a score from 1 to 4 for recency, number of orders and spend. The total puts them in one of four groups. The groups use purchases up to 8 September 2011, and the three months after that show whether they mean anything.

## Results

| Group | Customers | Median orders | Median spend | Bought again | Share of later revenue |
|---|---|---|---|---|---|
| Best | 663 | 7 | £2,473 | 89% | 61% |
| Loyal | 964 | 3 | £859 | 65% | 17% |
| Occasional | 710 | 2 | £397 | 48% | 10% |
| Lapsing | 1,023 | 1 | £202 | 35% | 12% |

![What each group did in the next three months](segments.png)

**I would start with the best group.** It is a fifth of the customers and three fifths of the later revenue, so losing one of them costs the most.

I also tried k-means clustering, which found similar groups. The simple scores are easier to explain to a marketing team, and k-means itself preferred two groups over four.

## Limitations

- The later months include the run-up to Christmas, when even lapsed customers of a gift shop come back.
- The groups show who is likely to buy, not who would respond to an offer.
