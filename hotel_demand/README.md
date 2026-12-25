# Hotel demand

How many rooms will each of two hotels have in use on each of the next 30 nights?

The data is made up by `make_data.py`: about 74,000 bookings over three years for a city hotel and a beach hotel, including cancellations and no-shows.

## Approach

1. **Clean**: remove bookings that cannot be real, such as no guests or more cars than adults.
2. **Count nights, not arrivals.** A three-night booking uses a room on all three nights.
3. **One model per hotel**, because their seasons differ.
4. **Compare two ways to handle cancellations**: forecast completed stays directly, or forecast all bookings and multiply by one minus the forecast cancellation rate.
5. **Add what is already known.** Thirty days ahead, many guests have booked. Prophet and CatBoost get the number of those bookings and their average details, after a check for inputs that overlap too much (variance inflation factor above 10).
6. **Tune on year two, test on year three**: 48 Prophet settings on four periods, then 12 test periods of 30 nights.

## Results

Average miss (MAPE) on year three:

| Model | City hotel | Beach hotel |
|---|---|---|
| Same weekday five weeks ago | 18.8% | 29.6% |
| Prophet on completed stays | 18.1% | 23.7% |
| Prophet on all bookings, less cancellations | 21.1% | 23.9% |
| CatBoost with early bookings | 7.5% | **11.4%** |
| Prophet with early bookings | **7.1%** | 12.1% |

![Actual and forecast rooms in use](forecasts.png)

Early bookings matter far more than the choice of model. Splitting out cancellations did not help, because two forecasts bring two errors.

## What I changed from my first version

My first model also used booking details, but it read them from the nights it was forecasting. Nobody has those a month ahead. Now it sees only bookings that were made, and not yet cancelled, 30 days before each night.

## Limits

Every night is forecast from the bookings known 30 days before it, although nearer nights already have more. Using those would help the first weeks. The made-up hotels have no holidays, events or room limit, all of which a real forecast needs.
