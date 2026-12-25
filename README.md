# Premier League spending and the league table

In 2015/16, Leicester City finished first and ranked **15th in transfer expenditure**. Manchester City spent the most and finished fourth. How often do those two rankings line up?

Across the 30 seasons in the [combined dataset](92-21-income_expenditure_table_positions.csv), the biggest spender won the league **five times**. My capstone looks at how club finances and recent results relate to finishing position, and how far annual spending patterns can be projected.

[Read the 38-page capstone](Project_Soccer.pdf) · [Explore the Quarto analysis](Project_Soccer.qmd) · [See the original proposal](Project-Proposal.pdf)

## From transfer records to two modeling tasks

```mermaid
flowchart TD
    A["Transfer income and expenditure"] --> C["Align club names and seasons"]
    B["League standings and match results"] --> C
    C --> D["606 club seasons from 1992/93 to 2021/22"]
    D --> E["Rank spending against final position"]
    D --> F["Classify finishing bands with a random forest"]
    D --> G["Fit annual spending series for six clubs"]
    G --> H["Explore 20-season ARIMA projections"]
```

The project includes Transfermarkt snapshots for [transfers](Income_expense_raw_1992-2021.json) and [standings](Epl_tables_raw_1992-2021.json). The R code reconciles club aliases, converts transfer amounts to millions of euros and separates goals scored from goals conceded. The combined table covers 50 clubs.

### Reproduce the opening comparison

This calculation runs in base R from the repository root. The `season` column records the starting year of the season.

```r
clubs <- read.csv("92-21-income_expenditure_table_positions.csv")
clubs$spend_rank <- ave(-clubs$expenditure_m, clubs$season, FUN = rank)
sum(clubs$position == 1 & clubs$spend_rank == 1)

subset(clubs, season == 2015 & (position == 1 | spend_rank == 1),
       select = c(club, expenditure_m, spend_rank, position))
```

## Reading the model results

The **500-tree random forest** groups finishes into four bands and uses seasons beginning in 2017 or later for testing. Two features, the rolling position average and spending efficiency, include the current season's finish. This makes the exercise useful for describing historical outcomes. A preseason forecast would need to lag those features and evaluate each season using only information available before kickoff.

The **ARIMA analysis** projects expenditure for six clubs with long histories. The lines on the final page illustrate what continuing past patterns could imply over 20 seasons. They carry considerable uncertainty about future ownership, league membership and market conditions.

For the financial sections, point the notebook's local CSV reads at `92-21-income_expenditure_table_positions.csv`. The similarly named `Income_expenditure_table_posItions_1992-2021.csv` contains standings only. The saved PDF provides the plots without requiring a fresh scrape or model fit.

## Related work in SURVMETH 640

The course collection includes [regularized regression](assignment2.Rmd), [bagging and XGBoost](assignment3.qmd), [model interpretation and bias](assignment4-1.pdf), lecture slides and example scripts. The [DCGAN notebook](dcgan.ipynb) credits the TensorFlow Authors.

Namit Shrivastava · Machine Learning for Survey and Data Scientists · University of Michigan
