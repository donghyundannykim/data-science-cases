# Marketing channels

Two marketing channels bring in new members. B costs more per member than A. Is it worth it?

The data is made up by `make_data.py`: about 60,000 members, with join month, age group, visits and revenue. A new member costs $12 through A and $21 through B.

## Approach

1. **Keep everyone.** Members who joined and never came back have no activity records. I keep them and count them as zero, because the channel was still paid for them.
2. **Remove extreme members** with an isolation forest (0.5% of them).
3. **Give each metric a job before looking.** Profit per member decides. Revenue per member supports it. Visits per member is a safety check that must not get worse.
4. **Test whether B is better than A** with a one-sided Welch t-test, which allows groups of different size and spread.
5. **Ask what drives revenue** with a random forest, then check each lead by hand.

## Results

| Per member | A | B | Difference (95% range) |
|---|---|---|---|
| **Profit** (decides) | $2.94 | $4.49 | $1.54 ($1.33 to $1.76) |
| Revenue | $14.94 | $25.49 | $10.54 ($10.33 to $10.76) |
| Visits (safety check) | 11.9 | 13.0 | 1.1 (1.0 to 1.3) |

![Revenue per member by channel](revenue.png)

B is the better channel. It stays ahead until a new member costs more than $22.54, which is $1.54 above its price today.

## What I learned

The random forest first said that visits drive revenue. That was only the members who never came back: no visits and no revenue. Among members who did come back, visits explain almost nothing, and the month they joined matters most. Early members are worth about $3.40 more.

## Limits

People choose their channel, so this is not a randomised test. A channel may simply reach people who spend more. Before moving the budget I would run a real experiment, and check that B still finds good members when it spends more.
