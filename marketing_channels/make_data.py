"""Make up the members of an app who joined through two marketing channels."""

import numpy as np
import pandas as pd

AGES = ["18-24", "25-34", "35-44", "45-54", "55+"]


def make_data(members: int = 60_000, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return a table of members and a table of their activity, with the usual gaps."""
    rng = np.random.default_rng(seed)
    users = pd.DataFrame(
        {
            "user_id": np.arange(members),
            "channel": rng.choice(["A", "B"], members, p=[0.6, 0.4]),
            "sex": rng.choice(["female", "male"], members),
            "age_group": rng.choice(AGES, members, p=[0.2, 0.3, 0.25, 0.15, 0.1]),
            "os": rng.choice(["Android", "iOS"], members, p=[0.55, 0.45]),
            "joined": pd.Timestamp("2025-01-01") + pd.to_timedelta(rng.integers(0, 180, members), unit="D"),
        }
    )
    b = users["channel"] == "B"
    months_earlier = 5 - (users["joined"].dt.month - 1)
    visits = rng.negative_binomial(3, 0.2, members) + 1 + b * rng.poisson(1.2, members)
    # Revenue depends on the channel and on how long ago someone joined.
    # It does not depend on sex, age, phone or visits.
    revenue = rng.gamma(4, np.where(b, 6.2, 3.6) * (1 + 0.05 * months_earlier), members)

    activity = pd.DataFrame({"user_id": users["user_id"], "visits": visits, "revenue": revenue.round(2)})
    odd = rng.choice(members, members // 300, replace=False)  # test accounts and resellers
    activity.loc[odd, "revenue"] *= rng.uniform(8, 25, len(odd))
    activity.loc[odd, "visits"] *= rng.integers(5, 15, len(odd))
    activity = activity[rng.random(members) > 0.08]  # members who never came back have no row
    users.loc[rng.random(members) < 0.02, "age_group"] = None
    return users, activity
