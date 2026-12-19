import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from src.data.load import load_raw_data
from src.preprocessing.pipeline import clean_data


def run_eda(config=None):

    # Load the original hotel booking dataset
    df = load_raw_data(config)

    # Apply shared cleaning before performing EDA
    df = clean_data(df)

    # Create the directory for saving EDA figures
    Path("outputs/figures").mkdir(parents=True, exist_ok=True)

    # Calculate the overall cancellation percentage
    print("\nOverall Cancellation Rate:")
    print(df["IsCanceled"].mean() * 100)

    counts = df["IsCanceled"].value_counts()

    # Create a bar chart to compare booking statuses
    plt.figure()
    plt.bar(["Not Canceled", "Canceled"], [counts[0], counts[1]])
    plt.title("Booking Cancellation")
    plt.xlabel("Booking Status")
    plt.ylabel("Number of Bookings")
    plt.savefig("outputs/figures/booking_cancellation.png")
    plt.show()

    # Group bookings by deposit type and calculate
    deposit_rate = df.groupby("DepositType")["IsCanceled"].mean() * 100
    print("\nCancellation Rate by Deposit Type:")
    print(deposit_rate)

    # Visualize cancellation rates across deposit types
    plt.figure()
    plt.bar(deposit_rate.index, deposit_rate.values)
    plt.title("Cancellation Rate by Deposit Type")
    plt.xlabel("Deposit Type")
    plt.ylabel("Cancellation Rate (%)")
    plt.savefig("outputs/figures/cancellation_by_deposit.png")
    plt.show()

    # Calculate the cancellation percentage for each market segment (no3 el hagz meen hgz)
    market_rate = df.groupby("MarketSegment")["IsCanceled"].mean() * 100
    print("\nCancellation Rate by Market Segment:")
    print(market_rate)

    plt.figure(figsize=(9, 5))
    plt.barh(market_rate.index, market_rate.values)
    plt.title("Cancellation Rate by Market Segment")
    plt.xlabel("Cancellation Rate (%)")
    plt.ylabel("Market Segment")
    plt.tight_layout()
    plt.savefig("outputs/figures/cancellation_by_market.png")
    plt.show()

    # Calculate the cancellation percentage for each arrival month
    month_rate = df.groupby("ArrivalDateMonth")["IsCanceled"].mean() * 100
    print("\nCancellation Rate by Month:")
    print(month_rate)

    months = [
        "January", "February", "March", "April",
        "May", "June", "July", "August",
        "September", "October", "November", "December"
    ]

    month_rate = month_rate.reindex(months)

    # Visualize monthly cancellation trends
    plt.figure(figsize=(10, 5))
    plt.plot(month_rate.index, month_rate.values, marker="o")
    plt.title("Cancellation Rate by Month")
    plt.xlabel("Arrival Month")
    plt.ylabel("Cancellation Rate (%)")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig("outputs/figures/cancellation_by_month.png")
    plt.show()

    # leadtime is the time from reservation to get to the hotel
    # Divide lead time into meaningful booking intervals
    df["LeadTimeGroup"] = pd.cut(
        df["LeadTime"],
        bins=[-1, 30, 90, 180, 365, float("inf")],
        labels=["0-30", "31-90", "91-180", "181-365", "365+"]
    )

    # Calculate cancellation rates for non-empty lead time groups
    lead_rate = df.groupby(
        "LeadTimeGroup", observed=True
    )["IsCanceled"].mean() * 100

    print("\nCancellation Rate by Lead Time:")
    print(lead_rate)

    # Visualize the relationship between lead time and cancellation
    # the visualization indicates that leadtime is a good feature
    plt.figure(figsize=(8, 5))
    plt.bar(lead_rate.index, lead_rate.values)
    plt.title("Cancellation Rate by Lead Time")
    plt.xlabel("Lead Time (Days)")
    plt.ylabel("Cancellation Rate (%)")
    plt.tight_layout()
    plt.savefig("outputs/figures/cancellation_by_leadtime.png")
    plt.show()

    # Visualize the distribution of lead time
    # to identify skewness and potential outliers
    plt.figure(figsize=(8, 5))
    plt.hist(df["LeadTime"], bins=30)
    plt.title("Lead Time Distribution")
    plt.xlabel("Lead Time (Days)")
    plt.ylabel("Number of Bookings")
    plt.tight_layout()
    plt.savefig("outputs/figures/leadtime_distribution.png")
    plt.show()

    # ADR is the average price in one night
    # Visualize the full ADR distribution
    # to identify skewness and extreme values
    plt.figure(figsize=(8, 5))
    plt.hist(df["ADR"], bins=30)
    plt.title("ADR Distribution")
    plt.xlabel("Average Daily Rate")
    plt.ylabel("Number of Bookings")
    plt.tight_layout()
    plt.savefig("outputs/figures/adr_distribution.png")
    plt.show()

    # Focus on common ADR values for better visualization
    # without modifying the original dataset
    plt.figure(figsize=(8, 5))
    plt.hist(df["ADR"], bins=30, range=(0, 300))
    plt.title("ADR Distribution (0-300)")
    plt.xlabel("Average Daily Rate")
    plt.ylabel("Number of Bookings")
    plt.tight_layout()
    plt.savefig("outputs/figures/adr_distribution_zoomed.png")
    plt.show()

    # feature engineering (creating new feature) will use in k-means in 2,3 
    # in baseline we used each column alone
    df["TotalNights"] = (
        df["StaysInWeekendNights"] + df["StaysInWeekNights"]
    )

    print("\nTotal Nights Summary:")
    print(df["TotalNights"].describe())

    # Visualize the distribution of booking durations
    plt.figure(figsize=(8, 5))
    plt.hist(df["TotalNights"], bins=30)
    plt.title("Total Nights Distribution")
    plt.xlabel("Total Nights")
    plt.ylabel("Number of Bookings")
    plt.tight_layout()
    plt.savefig("outputs/figures/total_nights_distribution.png")
    plt.show()
    
    # to know if the price change from seasones
    adr_month = df.groupby("ArrivalDateMonth")["ADR"].mean()
    adr_month = adr_month.reindex(months)

    print("\nAverage ADR by Month:")
    print(adr_month)

    # Visualize seasonal patterns in hotel prices
    plt.figure(figsize=(10, 5))
    plt.plot(adr_month.index, adr_month.values, marker="o")
    plt.title("Average ADR by Month")
    plt.xlabel("Arrival Month")
    plt.ylabel("Average Daily Rate")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig("outputs/figures/adr_by_month.png")
    plt.show()

    # Calculate the average ADR for each arrival year
    # and sort the results chronologically
    adr_year = df.groupby("ArrivalDateYear")["ADR"].mean().sort_index()

    print("\nAverage ADR by Year:")
    print(adr_year)

    plt.figure(figsize=(8, 5))
    plt.bar(adr_year.index.astype(str), adr_year.values)
    plt.title("Average ADR by Year")
    plt.xlabel("Arrival Year")
    plt.ylabel("Average Daily Rate")
    plt.tight_layout()
    plt.savefig("outputs/figures/adr_by_year.png")
    plt.show()

    # Calculate the average ADR for each reserved room type
    # and sort the results from lowest to highest
    adr_room = df.groupby("ReservedRoomType")["ADR"].mean().sort_values()

    print("\nAverage ADR by Room Type:")
    print(adr_room)

    # Compare average prices across different room types
    plt.figure(figsize=(9, 5))
    plt.bar(adr_room.index, adr_room.values)
    plt.title("Average ADR by Room Type")
    plt.xlabel("Reserved Room Type")
    plt.ylabel("Average Daily Rate")
    plt.tight_layout()
    plt.savefig("outputs/figures/adr_by_room_type.png")
    plt.show()

    # Create a feature representing the total number of guests
    df["TotalGuests"] = (
        df["Adults"] + df["Children"] + df["Babies"]
    )

    adr_guests = df.groupby("TotalGuests")["ADR"].mean()

    print("\nAverage ADR by Guest Count:")
    print(adr_guests)

    # Visualize the relationship between guest count and ADR
    plt.figure(figsize=(9, 5))
    plt.bar(adr_guests.index, adr_guests.values)
    plt.title("Average ADR by Guest Count")
    plt.xlabel("Number of Guests")
    plt.ylabel("Average Daily Rate")
    plt.tight_layout()
    plt.savefig("outputs/figures/adr_by_guest_count.png")
    plt.show()


if __name__ == "__main__":
    run_eda()