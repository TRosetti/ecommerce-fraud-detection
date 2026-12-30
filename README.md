# E-commerce Fraud Detection at a Guest Checkout

Capstone 1 project for [ML Zoomcamp 2026](https://github.com/DataTalksClub/machine-learning-zoomcamp): a model that scores each purchase at a one-page guest checkout and decides whether to approve it, send it to review or block it.

> Work in progress.

## Problem description

Many online stores use a **one-page guest checkout**: the buyer pays without creating an account or logging in. Fewer steps mean more completed sales, but the store also knows very little about who is buying.

Fraudsters take advantage of that. They buy with stolen card details, and when the real cardholder disputes the charge, the store gets a **chargeback**: it returns the money, loses the goods it already shipped and pays a fee. A store with too many chargebacks can also lose its merchant account.

**What the model does.** When the buyer clicks *Pay*, the checkout sends the purchase to the model's API, which returns the probability that the purchase is fraud. The model uses only what a guest checkout knows at that moment:

- purchase value
- browser and traffic source (SEO, ads or direct)
- country of the IP address
- hour and day of the week
- how many earlier purchases came from the same device and from the same IP

**How the score is used.** Two thresholds turn the probability into one of three decisions:

| Score | Decision |
|---|---|
| Low | **Approve:** charge the card |
| Middle | **Review:** hold the order until the fraud team checks it |
| High | **Block:** decline the purchase |

The thresholds come from the cost of each mistake, not from a default of 0.5. Approving a fraud costs the purchase value. Blocking a good customer costs the lost margin and the customer's goodwill.

**What account data would add.** A second model also uses data that exists only when buyers register: time between sign-up and purchase, age and sex. Comparing the two models shows how much fraud detection a store gives up when it lets buyers check out without an account.

## Dataset

[Fraud ecommerce](https://www.kaggle.com/datasets/vbinh002/fraud-ecommerce), from Kaggle. It has two files:

| File | Rows | Content |
|---|---|---|
| `Fraud_Data.csv` | 151,112 | One row per purchase, January to December 2015 |
| `IpAddress_to_Country.csv` | 138,846 | IP address ranges and their country (235 countries) |

Columns of `Fraud_Data.csv`:

| Column | Description | Used for |
|---|---|---|
| `user_id` | Account ID | Dropped |
| `signup_time` | When the account was created | Account model only: time from sign-up to purchase |
| `purchase_time` | When the purchase was made | Hour and day of week; splitting the data by time |
| `purchase_value` | Purchase amount (9 to 154) | Feature |
| `device_id` | Device ID | Counting earlier purchases from the same device |
| `source` | Traffic source: `SEO`, `Ads` or `Direct` | Feature |
| `browser` | `Chrome`, `IE`, `Safari`, `FireFox` or `Opera` | Feature |
| `sex` | `M` or `F` | Account model only |
| `age` | Buyer's age (18 to 76) | Account model only |
| `ip_address` | IP address, stored as a number | Country, and counting earlier purchases from the same IP |
| `class` | 1 = fraud, 0 = legitimate | Target |

What stands out:

- **14,151 purchases are fraud, 9.4% of the total.** With classes this imbalanced, accuracy is misleading: a model that approves everything is 90.6% accurate and catches no fraud. The main metric is PR-AUC (average precision), with ROC AUC as a second metric.
- **There are no missing values or duplicate rows.**
- **Each `user_id` appears only once,** so every account makes a single purchase. As in a guest checkout, there is no buyer history: the only repeat signals come from the device and the IP.
- **IP addresses are stored as numbers.** The country is the one whose range in `IpAddress_to_Country.csv` contains the IP, so finding it takes a range lookup, not a plain join.

### Getting the data

The dataset's license on Kaggle is "Unknown", so the CSV files are not in this repository. To get them:

1. Download the dataset from its [Kaggle page](https://www.kaggle.com/datasets/vbinh002/fraud-ecommerce). This needs a free Kaggle account.
2. Unzip it into the `data/` folder:

   ```
   data/
   ├── Fraud_Data.csv
   └── IpAddress_to_Country.csv
   ```

If you have a [Kaggle API token](https://www.kaggle.com/docs/api) set up, you can use the Kaggle CLI instead:

```bash
uvx kaggle datasets download vbinh002/fraud-ecommerce -p data --unzip
```

## Approach

- **Split by time:** the oldest purchases go to training, the next ones to validation and the most recent ones to testing, the same way the model would run in production.
- **Models:** logistic regression, decision tree, random forest and XGBoost. Each one is tuned and trained both with and without extra weight on the fraud class.
- **Account comparison:** the best model is trained again with the account features.
- **Thresholds:** set from the cost of approving a fraud and of blocking a good customer.

## Results

_TODO: EDA summary, model comparison, guest model vs. account model, and the chosen thresholds._

## How to run

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run this from the project folder:

```bash
uv sync
```

> macOS only: XGBoost needs the OpenMP runtime (`brew install libomp`).

Download the data as described in [Getting the data](#getting-the-data), then start Jupyter:

```bash
uv run jupyter notebook
```

_TODO: training script, prediction API, Docker and cloud deployment._

## Next steps

The dataset lacks signals that real checkouts use against fraud and that would likely improve the model:

- disposable e-mail addresses
- card issued in a different country from the IP
- shipping address different from the billing address
- declined payment attempts before the purchase

## Use of AI

I use Claude (Anthropic) as an assistant in this project. So far, it has:

- helped me plan the steps of the project and set up the repository (the uv environment and git)
- computed the dataset statistics shown in [Dataset](#dataset), from the files I downloaded
- written this README from my description of the problem, and I reviewed it
- explained the pandas methods I needed (such as `pd.merge_asof`) with small examples of its own, and reviewed the notebook code I wrote
- translated and edited my summary of the first data checks
- written the end of the IP-to-country step in the notebook: the breakdown of the IPs with no country, dropping the range columns, the share of unknown countries, the top countries and the notes that explain them
- written the notes that explain the repeat-purchase counts, the account features and the feature lists, the labels of two printed results, and the summary of the data preparation
- written the loop that checks the time-based split, and the notes that explain the split
- fixed my first version of the fraud-rate-by-month chart (tick labels, average line, legend and titles), split out its table and written the note under it
- written the rest of the EDA, from the risk-ratio tables on: the tables with and without the January attack, mutual information, correlations, the purchase value comparison, their notes and the EDA summary
- written the models section: the four models and their parameter grids, the boosting-rounds check, the class-weight tests, the comparison and precision-recall curves, the tests without January and with the account features, their notes and the summary

I downloaded the dataset and checked its contents myself. Up to the fraud-rate-by-month chart, I wrote the rest of the notebook code and Claude reviewed it. From the risk-ratio tables on, to finish on time, Claude writes the code and I review it. I'll update this section as the project progresses.
