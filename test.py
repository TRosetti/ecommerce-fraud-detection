"""Send three example purchases to the API and print each decision.

Usage: python test.py [URL]   (default: http://localhost:9696/predict)
"""

import sys

import requests

url = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:9696/predict"

# Three purchases from the test period, one for each decision
purchases = {
    "first purchase from this device": {
        "purchase_value": 50,
        "source": "Ads",
        "browser": "Chrome",
        "country": "China",
        "purchase_hour": 15,
        "purchase_weekday": 6,
        "device_purchases_before": 0,
        "ip_purchases_before": 0,
    },
    "device used once before (SEO)": {
        "purchase_value": 30,
        "source": "SEO",
        "browser": "Chrome",
        "country": "Portugal",
        "purchase_hour": 15,
        "purchase_weekday": 6,
        "device_purchases_before": 1,
        "ip_purchases_before": 0,
    },
    "device used once before (direct)": {
        "purchase_value": 33,
        "source": "Direct",
        "browser": "IE",
        "country": "France",
        "purchase_hour": 16,
        "purchase_weekday": 6,
        "device_purchases_before": 1,
        "ip_purchases_before": 0,
    },
}

for name, purchase in purchases.items():
    response = requests.post(url, json=purchase, timeout=10)
    response.raise_for_status()
    result = response.json()
    print(f"{name:<34} fraud probability {result['fraud_probability']:.3f} -> {result['decision']}")
