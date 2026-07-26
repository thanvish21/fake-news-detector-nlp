#!/usr/bin/env python3
"""
Synthetic Bank Statement Dataset Generator
Creates a diverse expense dataset for personal finance NLP categorization.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import os

# Set seed for reproducibility
np.random.seed(42)
random.seed(42)

# Merchant patterns per category (15-20 distinct merchants per category)
MERCHANT_PATTERNS = {
    "Shopping": [
        "AMAZON MARKETPLACE",
        "TARGET STORE",
        "WALMART SUPERCENTER",
        "BEST BUY ELECTRONICS",
        "COSTCO WHOLESALE",
        "HOME DEPOT SUPPLY",
        "LOWES HOME IMPROVEMENT",
        "IKEA FURNITURE",
        "MACYS DEPARTMENT STORE",
        "NORDSTROM APPAREL",
        "BED BATH BEYOND",
        "DOLLAR GENERAL",
        "DOLLAR TREE STORE",
        "MARSHALLS DISCOUNT",
        "TJ MAXX CLOTHING",
        "WILLIAMS SONOMA HOME",
        "REI OUTDOOR GEAR",
        "BABIES R US",
        "PETSMART PET STORE",
        "PETCO ANIMAL SUPPLIES",
    ],
    "Food": [
        "STARBUCKS COFFEE",
        "MCDONALDS FAST FOOD",
        "WHOLE FOODS MARKET",
        "CHIPOTLE MEXICAN GRILL",
        "SUBWAY SANDWICHES",
        "CHICK-FIL-A",
        "PANERA BREAD",
        "TRADER JOES GROCERY",
        "SAFEWAY GROCERY",
        "KROGER SUPERMARKET",
        "PUBLIX SUPER MARKET",
        "WENDYS RESTAURANT",
        "DUNKIN DONUTS",
        "BURGER KING",
        "PAPA JOHNS PIZZA",
        "DOMINOS PIZZA",
        "LITTLE CAESARS PIZZA",
        "APPLEBEES GRILL",
        "OUTBACK STEAKHOUSE",
        " olive garden ITALIAN",
    ],
    "Transport": [
        "UBER TRIP",
        "LYFT RIDE",
        "SHELL GAS STATION",
        "CHEVRON GAS",
        "EXXON MOBIL STATION",
        "BP GAS STATION",
        "ARCO AM PM",
        "VALERO GAS",
        "SPOTHERO PARKING",
        "AIRBNB TRAVEL",
        "EXPEDIA BOOKING",
        "UNITED AIRLINES",
        "DELTA AIRLINES",
        "SOUTHWEST AIRLINES",
        "AMTRAK TRAIN",
        "GREYHOUND BUS",
        "ZIPCAR RENTAL",
        "ENTERPRISE RENTALS",
        "HERTZ CAR RENTAL",
        "NATIONAL CAR RENTAL",
    ],
    "Entertainment": [
        "NETFLIX SUBSCRIPTION",
        "SPOTIFY PREMIUM",
        "AMC THEATERS",
        "REGAL CINEMAS",
        "DISNEY PLUS",
        "HBO MAX SUBSCRIPTION",
        "HULU STREAMING",
        "APPLE TV PLUS",
        "YOUTUBE PREMIUM",
        "TICKETMASTER",
        "EVENTBRITE",
        "STEAM GAMES",
        "PLAYSTATION STORE",
        "XBOX STORE",
        "NINTENDO ESHOP",
        "BOWLING ALLEY",
        "MINI GOLF COURSE",
        "TOPGOLF",
        "LASERTAG ARENA",
        "ESCAPE ROOM INC",
    ],
    "Utilities": [
        "ELECTRIC COMPANY UTILITY",
        "WATER BILL PAYMENT",
        "VERIZON WIRELESS",
        "AT&T WIRELESS",
        "T-MOBILE USA",
        "COMCAST XFINITY",
        "SPECTRUM INTERNET",
        "PG&E UTILITY",
        "SOCIAL SECURITY ONLINE",
        "IRS TAX PAYMENT",
        "STATE FARM INSURANCE",
        "GEICO INSURANCE",
        "PROGRESSIVE INSURANCE",
        "ALLSTATE INSURANCE",
        "COMCAST CABLE TV",
        "DIRECTV SATELLITE",
        "DISH NETWORK",
        "INTERNET PROVIDER",
        "PHONE COMPANY BILL",
        "GAS UTILITY COMPANY",
    ],
    "Other": [
        "CVS PHARMACY",
        "WALGREENS PHARMACY",
        "RITE AID PHARMACY",
        "ATM WITHDRAWAL",
        "BANK ATM FEE",
        "PAYPAL TRANSFER",
        "VENMO PAYMENT",
        "CASH APP TRANSFER",
        "WIRE TRANSFER",
        "CHECK CASHING",
        "COINBASE PURCHASE",
        "BINANCE CRYPTO",
        "GYM MEMBERSHIP",
        "PLANET FITNESS",
        "ANytime FITNESS",
        "LA FITNESS",
        "GOODWILL DONATION",
        "RED CROSS DONATION",
        "AMAZON DONATION",
        "TARGET CHARITY",
    ],
}

CATEGORIES = list(MERCHANT_PATTERNS.keys())

def generate_random_date(start_date, end_date):
    """Generate a random date between start_date and end_date."""
    delta = end_date - start_date
    random_days = random.randint(0, delta.days)
    return start_date + timedelta(days=random_days)

def generate_expense_data(n_rows=2000):
    """Generate synthetic expense data."""
    # Date range: 2023-01-01 to 2024-12-31
    start_date = datetime(2023, 1, 1)
    end_date = datetime(2024, 12, 31)

    records = []
    for i in range(1, n_rows + 1):
        # Select random category and merchant
        category = random.choice(CATEGORIES)
        merchant = random.choice(MERCHANT_PATTERNS[category])

        # Generate random amount between 1.0 and 500.0
        amount = round(random.uniform(1.0, 500.0), 2)

        # Generate random date
        date = generate_random_date(start_date, end_date)

        records.append({
            "transaction_id": i,
            "date": date.strftime("%Y-%m-%d"),
            "description": merchant,
            "amount": amount,
            "category": category,
        })

    return pd.DataFrame(records)

def clean_descriptions(df):
    """Clean descriptions: lowercase, strip whitespace."""
    df = df.copy()
    df["description"] = df["description"].str.lower().str.strip()
    return df

def stratified_split(df, test_ratio=0.2):
    """Perform stratified split by category."""
    from sklearn.model_selection import train_test_split
    train_df, test_df = train_test_split(
        df, test_size=test_ratio, stratify=df["category"], random_state=42
    )
    return train_df, test_df

def main():
    # Create directories
    base_path = "/home/thanvish/ds-portfolio/fake-news-detector-nlp"
    raw_path = os.path.join(base_path, "data/raw")
    processed_path = os.path.join(base_path, "data/processed")

    os.makedirs(raw_path, exist_ok=True)
    os.makedirs(processed_path, exist_ok=True)

    print("Generating synthetic expense data...")
    df = generate_expense_data(n_rows=2000)

    # Save raw data
    raw_file = os.path.join(raw_path, "expenses.csv")
    df.to_csv(raw_file, index=False)
    print(f"Raw data saved to: {raw_file}")
    print(f"  Total rows: {len(df)}")
    print(f"  Category distribution:\n{df['category'].value_counts().to_string()}")

    # Clean descriptions
    print("\nCleaning descriptions...")
    df_clean = clean_descriptions(df)

    # Save cleaned data
    clean_file = os.path.join(processed_path, "clean_expenses.csv")
    df_clean.to_csv(clean_file, index=False)
    print(f"Cleaned data saved to: {clean_file}")

    # Stratified split
    print("\nPerforming 80/20 stratified split...")
    train_df, test_df = stratified_split(df_clean, test_ratio=0.2)

    train_file = os.path.join(processed_path, "train.csv")
    test_file = os.path.join(processed_path, "test.csv")

    train_df.to_csv(train_file, index=False)
    test_df.to_csv(test_file, index=False)

    print(f"Training data saved to: {train_file}")
    print(f"  Rows: {len(train_df)}")
    print(f"  Category distribution:\n{train_df['category'].value_counts().to_string()}")

    print(f"\nTest data saved to: {test_file}")
    print(f"  Rows: {len(test_df)}")
    print(f"  Category distribution:\n{test_df['category'].value_counts().to_string()}")

    print("\nData generation complete!")

if __name__ == "__main__":
    main()