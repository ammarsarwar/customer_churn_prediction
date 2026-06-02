"""
generate_data.py

This script generates synthetic structured and unstructured data to simulate
a subscription service's customer base and customer support logs.
"""

import os
import random
import numpy as np
import pandas as pd

# Set random seed for reproducibility
np.random.seed(42)
random.seed(42)


def generate_structured_data(num_customers: int) -> pd.DataFrame:
    """Generates synthetic structured customer profile data."""
    customer_ids = [f"CUST_{1000 + i}" for i in range(num_customers)] 
    #This uses a list comprehension to generate a unique ID string for each customer, starting from CUST_1000 to CUST_1999 (if num_customers is 1000).


    ages = np.random.randint(18, 70, size=num_customers)
    genders = np.random.choice(["Male", "Female", "Other"], size=num_customers)
    tenure_months = np.random.randint(1, 60, size=num_customers)
    monthly_charges = np.round(np.random.uniform(10.0, 120.0, size=num_customers), 2)
    payment_methods = np.random.choice(
        ["Credit Card", "Bank Transfer", "Electronic Check"], size=num_customers
    )
    #np.random.randint(low, high, size): Generates random integers within a range. For example, ages will be uniformly distributed between 18 and 69.
    #np.random.choice(array, size): Randomly selects elements from the provided list for each customer.
    #np.random.uniform(low, high, size): Generates continuous decimal numbers (floating-point numbers) within a range.
    #np.round(..., 2): Rounds the generated charges to 2 decimal places to mimic actual monetary billing amounts (e.g., $45.79).
    



    # Let's create a loose relationship for the "churn" target variable.
    # Higher charges and lower tenure should slightly increase churn probability.
    churn_prob = 1 / (
        1 + np.exp(-(monthly_charges / 50.0 - tenure_months / 12.0))
    )
    # Add some random noise
    churn_prob += np.random.normal(0, 0.1, size=num_customers)
    churn_prob = np.clip(churn_prob, 0, 1)

    churn = (churn_prob > 0.5).astype(int)

    data = {
        "customer_id": customer_ids,
        "age": ages,
        "gender": genders,
        "tenure_months": tenure_months,
        "monthly_charges": monthly_charges,
        "payment_method": payment_methods,
        "churn": churn,
    }

    return pd.DataFrame(data)


def generate_unstructured_data(customer_ids: list) -> pd.DataFrame:
    """Generates synthetic unstructured text data (support tickets) for a subset of customers."""
    # We will simulate support tickets for roughly 60% of the customers
    ticket_customers = random.sample(customer_ids, k=int(len(customer_ids) * 0.6))

    ticket_templates = [
        "The application is crashing every time I try to load a video.",
        "I want to change my payment method from credit card to bank transfer.",
        "Your service is too slow. I might cancel my subscription soon.",
        "How do I update my profile picture? I cannot find the setting.",
        "I was billed twice this month. Please refund the extra charge.",
        "Great customer support, but the platform UI is very confusing.",
        "I cannot log in to my account. It says wrong password but I am sure it is correct.",
        "Is there a family plan discount available? I want to upgrade.",
        "The streaming quality is very poor, it keeps buffering.",
        "Please close my account immediately, I am no longer using this service.",
    ]

    tickets = []
    for cust_id in ticket_customers:
        # Some customers might have 1 ticket, others might have 2 or 3
        num_tickets = random.choice([1, 2, 3])
        for _ in range(num_tickets):
            text = random.choice(ticket_templates)
            tickets.append({"customer_id": cust_id, "ticket_text": text})

    return pd.DataFrame(tickets)


def main():
    # Define directories
    raw_data_dir = os.path.join("data", "raw")
    os.makedirs(raw_data_dir, exist_ok=True)

    print("Generating structured customer profiles...")
    df_structured = generate_structured_data(num_customers=1000)

    print("Generating unstructured customer support tickets...")
    customer_ids = df_structured["customer_id"].tolist()
    df_unstructured = generate_unstructured_data(customer_ids)

    # Save to CSV
    structured_path = os.path.join(raw_data_dir, "customer_metadata.csv")
    unstructured_path = os.path.join(raw_data_dir, "support_tickets.csv")

    df_structured.to_csv(structured_path, index=False)
    df_unstructured.to_csv(unstructured_path, index=False)

    print(f"Structured data saved to: {structured_path}")
    print(f"Unstructured data saved to: {unstructured_path}")


if __name__ == "__main__":
    main()