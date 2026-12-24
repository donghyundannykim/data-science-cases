# Price model

Can a model set the price of a product from its details, such as weight, photos, shipping cost and review score? The data has 676 monthly rows for 52 products.

## Results

The answer depends on how the data is split. R² is 1 for perfect predictions and 0 for always guessing the average price.

| Model | R², random rows | R², new products | Average miss, new products |
|---|---|---|---|
| Category average | 0.21 | -0.25 | 56 |
| Ridge regression | 0.37 | -0.32 | 58 |
| Gradient boosting | 0.95 | -0.26 | 50 |
| Random forest | 0.94 | -0.17 | 47 |
| Random forest with competitor prices | 0.95 | 0.05 | 38 |

The average price is 106, so a miss of 38 to 58 is too large to be useful.

**The high score was memory, not pricing.** Each product appears about 13 times, once a month, at a similar price. With a random split, the model has already seen the product it is asked to price. When whole products are held out, the score falls to about zero.

## What I learned

My first version used a random split and scored 0.98, which looked like a finished model. Now I ask what the model will face in real use, and hold out data the same way. A tool that prices new products has to be tested on new products.

Competitor prices helped the most, and 52 products are too few to learn the rest. I would collect more products before trying a more complex model.
