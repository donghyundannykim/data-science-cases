# Data science cases

Seven business problems, each solved with one script. I first worked on problems like these in 2024 with data I cannot share. In December 2026 I rebuilt them on made-up data, kept my original approach, and fixed the mistakes I found in it.

**All data here is made up.** Each folder has a `make_data.py` that creates it, so nothing needs downloading. The results show whether a method works, and say nothing about a real company.

| Case | Question | My approach | Result |
|---|---|---|---|
| [Marketing channels](marketing_channels) | Which of two channels brings better members? | One main metric, one backup, one safety check, then ask what drives the gap | Channel B earns $1.54 more profit per member, and stays ahead until a new member costs $22.54 |
| [Customer segments](customer_segments) | Which paying readers deserve attention? | A reading score and a paying score, grouped into four grades | The top grade made 54% of the next three months' payments |
| [Hotel demand](hotel_demand) | How many rooms will be in use over the next 30 nights? | Prophet per hotel, fed with bookings already made | 7% and 12% average miss, down from 18% and 24% |
| [Product recommender](product_recommender) | What do you show a user you know only by age and gender? | Clicks and purchases in one score, SVD, then an average per group | 40% clicked one of five picks, against 28% for bestsellers |
| [Price model](price_model) | What should a new product cost? | Compare with rivals, drop overlapping inputs, race 11 models | 8% average miss, against 11.5% for copying rivals |
| [Course dropout](course_dropout) | Which students should a school call after week one? | Turn related ratings into scores, then logistic regression against a random forest | 70% of the riskiest fifth drop out, against 41% overall |
| [Ad clicks](ad_clicks) | Which ads get clicked when one in a hundred does? | Drop most non-clicks, prepare the data four ways, tune four models | Ranks clicks well (AUC 0.71), while accuracy shows nothing |

## Run it

```bash
pip install -r requirements.txt
python marketing_channels/channels.py
```

The other scripts work the same way. Each takes from two seconds to a minute.
