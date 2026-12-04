"""Generates a realistic multi-table e-commerce dataset (customers, products, orders)."""
import numpy as np
import pandas as pd

FIRST = ["Olivia", "Liam", "Emma", "Noah", "Ava", "Ethan", "Sophia", "Mason", "Isabella", "Lucas",
         "Mia", "Aiden", "Amelia", "Elijah", "Harper", "Logan", "Ella", "James", "Aria", "Leo",
         "Priya", "Arjun", "Yuki", "Chen", "Fatima", "Omar", "Sofia", "Mateo", "Hana", "Diego"]
LAST = ["Smith", "Johnson", "Brown", "Garcia", "Miller", "Davis", "Martinez", "Lopez", "Wilson",
        "Anderson", "Taylor", "Thomas", "Moore", "Jackson", "Lee", "Patel", "Khan", "Tanaka",
        "Silva", "Rossi", "Muller", "Nguyen", "Kim", "Singh", "Ali"]
COUNTRIES = {
    "United States": "North America", "Canada": "North America", "Germany": "Europe",
    "United Kingdom": "Europe", "France": "Europe", "India": "Asia-Pacific", "Japan": "Asia-Pacific",
    "Australia": "Asia-Pacific", "Brazil": "Latin America", "Mexico": "Latin America",
}
CATALOG = {
    "Electronics": [("Wireless Earbuds", 79), ("Smart Watch", 199), ("Bluetooth Speaker", 59),
                    ("4K Webcam", 89), ("Mechanical Keyboard", 119), ("Gaming Mouse", 49),
                    ("Portable Charger", 35), ("Noise-Cancelling Headphones", 249)],
    "Home & Kitchen": [("Air Fryer", 129), ("Espresso Machine", 299), ("Blender", 79),
                       ("Robot Vacuum", 349), ("Cookware Set", 159), ("Smart Thermostat", 189),
                       ("Electric Kettle", 45)],
    "Fashion": [("Running Shoes", 110), ("Leather Backpack", 95), ("Denim Jacket", 85),
                ("Sunglasses", 65), ("Wool Sweater", 75), ("Classic Watch", 140)],
    "Sports & Outdoors": [("Yoga Mat", 30), ("Camping Tent", 220), ("Dumbbell Set", 150),
                          ("Hiking Boots", 130), ("Insulated Bottle", 28)],
    "Beauty": [("Skincare Set", 70), ("Hair Dryer", 90), ("Perfume", 85)],
}


def generate_sample_data(seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    n_customers, n_orders = 250, 2000

    # ---- products ----
    rows, pid = [], 1
    for category, items in CATALOG.items():
        for name, price in items:
            rows.append({"product_id": pid, "product_name": name, "category": category,
                         "unit_price": float(price),
                         "cost": round(price * rng.uniform(0.45, 0.7), 2)})
            pid += 1
    products = pd.DataFrame(rows)

    # ---- customers ----
    countries = list(COUNTRIES)
    c_country = rng.choice(countries, n_customers, p=[.28, .08, .1, .1, .06, .12, .08, .05, .07, .06])
    names = [f"{rng.choice(FIRST)} {rng.choice(LAST)}" for _ in range(n_customers)]
    signup = pd.to_datetime("2023-01-01") + pd.to_timedelta(rng.integers(0, 700, n_customers), unit="D")
    customers = pd.DataFrame({
        "customer_id": np.arange(1, n_customers + 1),
        "name": names,
        "email": [f"{n.lower().replace(' ', '.')}{i}@example.com" for i, n in enumerate(names, 1)],
        "country": c_country,
        "region": [COUNTRIES[c] for c in c_country],
        "segment": rng.choice(["Consumer", "Small Business", "Enterprise"], n_customers, p=[.65, .25, .1]),
        "signup_date": signup.strftime("%Y-%m-%d"),
    })

    # ---- orders (popular products + seasonality) ----
    weights = rng.dirichlet(np.ones(len(products)) * 2)
    prod_ids = rng.choice(products["product_id"], n_orders, p=weights)
    start = pd.to_datetime("2024-01-01")
    day_offsets = rng.integers(0, 700, n_orders)
    dates = start + pd.to_timedelta(day_offsets, unit="D")
    qty = rng.choice([1, 2, 3, 4, 5], n_orders, p=[.55, .25, .1, .06, .04])
    discount = rng.choice([0, 5, 10, 15, 20], n_orders, p=[.5, .2, .15, .1, .05])
    price_map = products.set_index("product_id")["unit_price"]
    total = np.round(qty * price_map.loc[prod_ids].values * (1 - discount / 100), 2)
    orders = pd.DataFrame({
        "order_id": np.arange(1001, 1001 + n_orders),
        "customer_id": rng.integers(1, n_customers + 1, n_orders),
        "product_id": prod_ids,
        "order_date": dates.strftime("%Y-%m-%d"),
        "quantity": qty,
        "discount_pct": discount,
        "status": rng.choice(["Completed", "Shipped", "Cancelled", "Returned"], n_orders,
                             p=[.7, .15, .08, .07]),
        "total_amount": total,
    }).sort_values("order_date").reset_index(drop=True)

    return {"customers": customers, "products": products, "orders": orders}
