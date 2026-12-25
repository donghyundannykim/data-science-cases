# Course dropout

An online school can call one in five new students after their first week. Whom should it call?

The data is made up by `make_data.py`: 22,000 sign-ups by 14,000 students, with a short survey after the first week. 41% of them drop out.

## Approach

1. **Join sign-ups and surveys on student and course**, because one student can take several courses.
2. **Turn seven ratings into two scores.** Two ratings of the teaching move together (correlation 0.57), and so do two ratings of the platform. Across the two themes there is no link. One average per theme says the same with fewer inputs.
3. **Turn numbers into groups** where that is easier to read: five age groups, and short, medium and long courses.
4. **Read the empty cells.** No waiting time before the first lesson means the student has not started, so it gets its own column.
5. **Compare logistic regression with a random forest**, with all courses of one student on the same side of the split.

## Results

| Model | F1 | AUC | Dropouts among the riskiest fifth |
|---|---|---|---|
| Say everyone finishes | 0.37 | 0.500 | 42% |
| Logistic regression | 0.65 | 0.716 | 69% |
| **Random forest** | **0.65** | **0.726** | **70%** |
| Random forest, seven separate ratings | 0.65 | 0.727 | 71% |

Calls to the riskiest fifth would reach a student who really drops out seven times in ten, against four in ten for calls at random. The two scores work as well as the seven ratings behind them. The forest is barely better than logistic regression, so I would start with the simpler one.

![Dropout by teaching score, for students who pay themselves and students whose employer pays](dropout.png)

The teaching score matters most, but only for students who pay for themselves. When an employer pays, the length of the course matters instead: 23% drop out of short courses and 46% of long ones. The first group needs better lessons, and the second needs time.

## Two mistakes worth avoiding

I have made both, so the script shows what they do.

- **Joining on the student alone.** It pairs every course of a student with every survey, and 22,143 sign-ups become 44,903 rows.
- **Leaving the student number among the inputs.** The forest then leans on it more than on anything else, although it means nothing.

Together they lower the AUC from 0.726 to 0.695.

## Limits

The model says who is likely to leave, not whom a call would keep. To learn that, the school should call a random half of the riskiest students and compare. Students who skip the survey are not in this data, and they may be the ones closest to leaving.
