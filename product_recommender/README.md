# Product recommender

Recommends ten products to each customer of an online gift shop, using only what they and others bought before.

## Approach

The models learn from purchases up to 8 September 2011 and are tested on the three months after that. Products a customer had already bought are removed from both the recommendations and the test, because suggesting a repeat purchase is too easy.

- **Similar products** scores a product by how often its buyers also bought what this customer has.
- **Matrix factors** compresses the purchase history into 30 underlying tastes with a truncated SVD.

## Results

For 1,849 customers who bought something new:

| Model | At least one right in the top 10 | Share of the 10 that were right | Different products shown |
|---|---|---|---|
| Random | 11% | 1.2% | 2,807 |
| Most popular | 33% | 4.7% | 63 |
| Similar products | 45% | 8.7% | 925 |
| **Matrix factors** | **49%** | **9.3%** | 451 |

Matrix factors was the most accurate. Similar products came close and showed twice as many different products, which may suit a shop that wants to sell more of its range.

## What I learned

Bestsellers and random picks are the numbers that make the others mean something. A first version of this project had no such test, and I could not have told a working recommender from a broken one.

## Limitations

- Many customers are wholesalers, whose habits differ from those of ordinary shoppers.
- New customers have no history, so they would need the bestseller list.
- A purchase after the cutoff may have happened without the recommendation. Only a live test would show the extra sales.
