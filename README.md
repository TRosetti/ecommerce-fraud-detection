# E-commerce Fraud Detection at a Guest Checkout

Capstone 1 project for [ML Zoomcamp 2026](https://github.com/DataTalksClub/machine-learning-zoomcamp): a model that scores each purchase at a one-page guest checkout and decides whether to approve it, send it to review or block it.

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
- **Thresholds:** set from the cost of approving a fraud, of blocking a good customer and of a manual review, with a limit on how many purchases the team can review.

## Results

All the numbers come from [notebook.ipynb](notebook.ipynb).

**EDA.** Most of the fraud in the training period is one bot attack in January: 7,600 purchases made 1 second after sign-up, all between 1 and 13 January. In January, 76.5% of the purchases are fraud; from February to August the rate stays between 4.5% and 4.8% every month. Outside the attack, the one strong signal is a device that was used before: about 23% fraud, 5 times the average. The other features (source, browser, country, hour, purchase value) barely move the fraud rate. Validation and test have no bots and 4.6% fraud, so a random model has a PR-AUC of 0.046.

**Models.** Best result of each model on validation:

| Model | Parameters | PR-AUC | ROC AUC |
|---|---|---|---|
| Logistic regression | `C=10`, balanced class weights | 0.113 | 0.621 |
| Decision tree | `max_depth=15`, `min_samples_leaf=200` | 0.121 | 0.611 |
| Random forest | 200 trees, `max_depth=20`, balanced class weights | 0.117 | 0.609 |
| **XGBoost** | `eta=0.05`, `max_depth=3`, `min_child_weight=1`, 200 rounds | **0.126** | **0.626** |
| Random model | | 0.046 | 0.500 |

XGBoost is the final model. Class weights only helped the logistic regression. Training without the January attack changed PR-AUC by only 0.002, so the final model keeps January and still knows what an attack looks like.

**Guest model vs. account model.** Adding the account features (time from sign-up to purchase, age and sex) gives a PR-AUC of 0.1260 against 0.1263 without them. Their signal was in the January bots, which validation doesn't have. In this dataset, a guest checkout loses nothing by not asking for an account.

**Decisions.** The costs are hypotheses, not data from a real shop:

- an approved fraud costs the purchase value;
- a blocked good customer costs a 20% margin on the purchase;
- a manual review costs 2, and the team can review at most 2% of the purchases.

With these costs, the thresholds chosen on validation are **review from 0.13** and **block from 0.19**. They stay the same for margins from 10% to 20%. From about 25%, blocking a good customer costs too much, and the model should review instead of blocking. The reason: blocking pays when the chance of fraud is above margin / (1 + margin), and a device used before has about 23% fraud.

**Test set** (used once, at the end):

- PR-AUC 0.144 (random model: 0.046) and ROC AUC 0.639.
- With the thresholds, the model cuts the cost of fraud by 11.8% against approving everything.
- It blocks 6.1% of the purchases, almost all of them from a device used before, and sends 0.7% to review. It stops 432 of the 1,389 frauds, and blocks 1,408 good customers to do it.

The gain is real but small. Without the bots, a guest checkout knows too little to tell most fraud from a normal purchase. [Next steps](#next-steps) lists the signals that would help.

## How to run

### Files

| File | What it does |
|---|---|
| `notebook.ipynb` | Data preparation, EDA, model selection, thresholds and the test evaluation |
| `train.py` | Trains the final model on train + validation, checks it on the test set and saves it to `model.bin` |
| `model.bin` | The trained model (DictVectorizer + XGBoost pipeline) and its two thresholds |
| `predict.py` | The web service (FastAPI): `POST /predict` scores a purchase, `GET /health` checks that it runs |
| `test.py` | Sends three example purchases to the service |
| `Dockerfile` | Container image of the service |
| `k8s/` | Kubernetes deployment and service, for a local [kind](https://kind.sigs.k8s.io/) cluster |
| `pyproject.toml`, `uv.lock` | Dependencies, managed with uv |

### Environment

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run this from the project folder:

```bash
uv sync
```

This creates a virtual environment in `.venv` with the exact versions from `uv.lock`. Run the commands below with `uv run`, or activate the environment first with `source .venv/bin/activate`.

> macOS only: XGBoost needs the OpenMP runtime (`brew install libomp`).

### Notebook

Download the data as described in [Getting the data](#getting-the-data), then start Jupyter and run all the cells of `notebook.ipynb` (about 3 minutes):

```bash
uv run jupyter notebook
```

### Training

```bash
uv run python train.py
```

It prints the test results and writes `model.bin`. The repository already has a `model.bin`, so you can run the service and the container without downloading the data.

### Web service

```bash
uv run uvicorn predict:app --host 0.0.0.0 --port 9696
```

In another terminal:

```bash
uv run python test.py
```

```
first purchase from this device    fraud probability 0.044 -> approve
device used once before (SEO)      fraud probability 0.186 -> review
device used once before (direct)   fraud probability 0.299 -> block
```

Or with `curl`:

```bash
curl -X POST http://localhost:9696/predict \
  -H "Content-Type: application/json" \
  -d '{"purchase_value": 33, "source": "Direct", "browser": "IE", "country": "France", "purchase_hour": 16, "purchase_weekday": 6, "device_purchases_before": 1, "ip_purchases_before": 0}'
```

The answer has the fraud probability and the decision: `{"fraud_probability": 0.299..., "decision": "block"}`. The interactive docs are at http://localhost:9696/docs.

The request has the 8 guest features. The checkout computes them before calling the service:

| Field | Values |
|---|---|
| `purchase_value` | Purchase amount, above 0 |
| `source` | `SEO`, `Ads` or `Direct` |
| `browser` | `Chrome`, `IE`, `Safari`, `FireFox` or `Opera` |
| `country` | Country of the IP address, or `Unknown` (the default) |
| `purchase_hour` | 0 to 23 |
| `purchase_weekday` | 0 (Monday) to 6 (Sunday) |
| `device_purchases_before` | Earlier purchases from the same device |
| `ip_purchases_before` | Earlier purchases from the same IP address |

In a real shop, the two repeat counts would come from the checkout's purchase history, for example a database or a cache keyed by device and IP.

### Docker

```bash
docker build -t fraud-detection:v1 .
docker run -it --rm -p 9696:9696 fraud-detection:v1
```

Then, in another terminal, `uv run python test.py`.

### Kubernetes (local, with kind)

The service runs on a local Kubernetes cluster created with [kind](https://kind.sigs.k8s.io/), as in module 10 of the course. You need kind and kubectl installed, and the image built in the previous step.

```bash
kind create cluster --name fraud
kind load docker-image fraud-detection:v1 --name fraud
kubectl apply -f k8s/
kubectl rollout status deployment/fraud-detection
kubectl port-forward service/fraud-detection 8080:80
```

In another terminal:

```bash
uv run python test.py http://localhost:8080/predict
```

The test on the kind cluster: on the left, the service and the port-forward handling the three requests; on the right, the three decisions.

![Testing the service on a local kind cluster](images/kind-test.png)

To remove the cluster: `kind delete cluster --name fraud`.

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
- written the decisions section (the cost-based thresholds and the margin test) and the final evaluation on the test set
- written `train.py`, `predict.py`, `test.py`, the `Dockerfile` and the Kubernetes files, and tested the service locally, in Docker and on a kind cluster
- written the Results and How to run sections of this README

I downloaded the dataset and checked its contents myself. Up to the fraud-rate-by-month chart, I wrote the rest of the notebook code and Claude reviewed it. From the risk-ratio tables on, to finish on time, Claude writes the code and I review it. I'll update this section as the project progresses.
