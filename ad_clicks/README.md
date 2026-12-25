# Ad clicks

An app shows 300,000 ads in two weeks and fewer than 1% are clicked. Which ones will be?

The data is made up by `make_data.py`, with missing values where a real app would have them, such as new users without a history.

## Approach

1. **Sample the non-clicks.** Keep every click and only enough of the rest for clicks to make up 45% or 50% of the training rows.
2. **Add the hour and the weekday.**
3. **Prepare the data four ways**: as it is, missing values as 0, scaled from 0 to 1, and Gaussian rank. Only XGBoost and LightGBM can read missing values, so only they get the first.
4. **Tune four models** on every version: XGBoost, LightGBM, random forest and logistic regression.
5. **Test on the last three days, with every row kept.** Settings are chosen on the three days before.
6. **Undo the sampling.** A model trained on half clicks thinks half of all ads get clicked, so its chances are converted back.

## Results

| Model | Best version | Accuracy | AUC | Log loss | Log loss before step 6 |
|---|---|---|---|---|---|
| Say no to everyone | | 99.1% | 0.500 | 0.0524 | |
| LightGBM | as is | 99.1% | 0.714 | **0.0495** | 0.544 |
| XGBoost | as is | 99.1% | 0.714 | 0.0496 | 0.543 |
| Random forest | scaled 0 to 1 | 99.1% | **0.715** | 0.0497 | 0.550 |
| Logistic regression | scaled 0 to 1 | 99.1% | 0.692 | 0.0504 | 0.572 |

AUC is the chance that a clicked ad is ranked above one that was not. Log loss measures how good the predicted chances are, and lower is better.

![Predicted and real click rate, by tenth](click_rate.png)

The three tree models are equally good. I would pick LightGBM, which was best on the validation days and needs no filling in or scaling. How the data was prepared made little difference to any of the tree models.

## What I changed from my first version

Every model in my first version scored 98% accuracy, and I took that as a good result. Saying that nobody ever clicks scores the same. Accuracy cannot tell these models apart, so I now use AUC and log loss.

## Limits

The app only sees clicks on ads it chose to show. Trying a few ads at random would teach it about the others.
