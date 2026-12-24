# Data science cases

Four short business problems, each solved with one script on public data. I worked on similar problems in 2024 with data I cannot share, so in December 2026 I rebuilt them on public datasets and tested them more carefully.

| Case | Question | Result |
|---|---|---|
| [Hotel demand](hotel_demand) | How many rooms will be occupied over the next four weeks? | 5% average miss, against 13% for repeating last week |
| [Product recommender](product_recommender) | Which new products will a customer buy next? | A right pick in the top 10 for 49% of customers, against 33% for bestsellers |
| [Customer segments](customer_segments) | Which customers are worth keeping close? | One in five customers brought in 61% of the next three months' revenue |
| [Price model](price_model) | Can a model price a product from its details? | No. A score of 0.95 fell to about zero on products it had never seen |

Every case is tested on data the model could not have seen at the time, such as later months or unseen products.

## Run it

```bash
pip install -r requirements.txt
```

Download the data into `data/` under these names, then run the script in each folder:

| File | Source |
|---|---|
| `hotels.csv` | [Hotel booking demand](https://github.com/rfordatascience/tidytuesday/tree/master/data/2020/2020-02-11), from Antonio, Almeida and Nunes (2019) |
| `online_retail.csv` | [Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail) from UCI, saved as CSV |
| `retail_price.csv` | [Retail price optimization](https://www.kaggle.com/datasets/suddharshan/retail-price-optimization) from Kaggle |
