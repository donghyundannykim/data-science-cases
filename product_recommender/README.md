# Product recommender

A shop knows only the age range and gender of a new user. Which five products should it show first?

The data is made up by `make_data.py`: 12,000 users, 900 products and five weeks of clicks and purchases. About one in eight users did not share their age and gender.

## Approach

1. **Look at the path to a purchase**: clicks before and after buying, days from first click to purchase, and spending by category and gender.
2. **One interest score**: clicks + 5 × purchases. Only 3.6% of user and product pairs end in a purchase, too few to learn from alone.
3. **SVD** fills in a rating for products a user has not seen.
4. **New users** get the five products with the highest average rating among users of the same age range and gender. Users who did not share theirs form their own group.
5. **Test on the last week**: 1,055 users who were not there before. The size of the SVD was chosen on the week before that.

## Results

| Five products picked by | New users who clicked at least one |
|---|---|
| Random | 2% |
| Bestsellers | 28% |
| **SVD ratings averaged by group** | **40%** |
| Average interest of the group, without SVD | 41% |

![Share of new users who clicked a recommendation](hit_rate.png)

Knowing the group is what helps. SVD adds nothing here, because averaging over a group already smooths out the noise. For new users I would ship the simple average, and keep SVD for returning users with their own history.

Other things the clicks show:

- People click about twice before buying, and half buy within 1.1 days, so a reminder should go out quickly.
- Expensive categories get fewer purchases per click but bring in more money per user.

## What I changed from my first version

A mistake in my first version meant that the final list was random products. I missed it because I had nothing to compare it with, so this one is measured against random picks and bestsellers.

## Limits

People can only click what they were shown, so the log favours products that were already popular. A live test would settle it.
