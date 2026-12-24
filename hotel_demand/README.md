# Hotel demand

Forecasts how many rooms two hotels in Portugal will have occupied on each of the next 28 nights.

## Approach

1. **Turn bookings into occupied rooms.** A booking counts for every night of the stay, not only the arrival day.
2. **Use what is known on the day.** The model sees the season, the weekday, recent occupancy and the rooms already booked for each night. Bookings that are cancelled later still count as booked, because nobody would know yet.
3. **Test it as it would be used.** Every week from September 2016 the model is retrained on past nights only, then forecasts the next 28. That gives 48 forecasts per hotel.

## Results

The miss is the total error as a share of all occupied rooms.

| Forecast | City hotel | Resort hotel |
|---|---|---|
| Same weekday last week | 12.8% | 13.4% |
| Boosted trees, past occupancy only | 10.8% | 10.6% |
| **Boosted trees with bookings so far** | **4.7%** | **4.5%** |

![Forecast error by week ahead](forecast_error.png)

**The bookings already made matter more than the model.** Swapping last week's numbers for a trained model cut the miss by about a fifth. Adding the rooms already booked more than halved what was left.

## Limitations

- The data covers two years, so each season is seen only once or twice.
- The data records how long guests stayed, which can differ from what they first booked. That makes the "bookings so far" input slightly better than it would be in practice.
- Neither hotel's room count is known, so the forecast is not capped at a full house.
