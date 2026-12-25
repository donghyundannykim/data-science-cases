# Price model

What should a product cost, given its details and what three rivals charge?

The data is made up by `make_data.py`: 80 products in seven categories over up to 24 months, with prices, sales, ratings, freight and three rivals.

## Approach

1. **Add features**: weekdays and weekend days in each month, and gaps in rating and freight cost against each rival.
2. **Drop overlapping inputs** one at a time until no variance inflation factor is above 10.
3. **Race 11 models**: three linear ones, a decision tree, five forests and boosted trees, a neural network and nearest neighbours.
4. **Test them in harder and harder ways**, first on months they had not seen, then on products they had not seen.

## Results

Average miss (MAPE) for some of the models. The rest are in [results.csv](results.csv).

| Model | New months | New products | New products, priced relative to rivals |
|---|---|---|---|
| **Ridge** | 10.9% | 14.8% | **8.4%** |
| CatBoost | 3.2% | 13.8% | 9.6% |
| Gradient boosting | 3.7% | 13.0% | 9.8% |
| XGBoost | 2.6% | 14.0% | 10.4% |
| Random forest | 2.3% | 13.9% | 10.7% |
| Copy the rivals' average | 11.5% | 11.5% | 11.5% |

![Average miss of each model under three tests](models.png)

On months it had not seen, a random forest looks almost perfect at 2.3%. It had simply memorised each product's price from other months. On new products, **every one of the 11 models did worse than copying the rivals' average price.**

What fixed it was a better question. Asked how far above or below its rivals a product should sit, a plain ridge regression misses by 8.4%.

## What I changed from my first version

I first picked XGBoost for its near-perfect score. One of its inputs was our price minus a rival's price, so the answer was already in the inputs. With that input back in, even linear regression scores a 0.0% miss (first column of `results.csv`).

## Limits

The model learns what prices are, not what they should be. The best price also depends on how sales react, which needs price tests. I compared 11 models on the same 80 products, so the winner's score is slightly flattering.
