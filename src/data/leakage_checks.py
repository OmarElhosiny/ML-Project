"""Reproduce every number used as evidence in reports/leakage_audit.md.

Run:  python -m src.data.leakage_checks
"""
import numpy as np
import pandas as pd

from src.data.load import load_raw_data
from src.preprocessing.pipeline import clean_data

MONTHS = {
    name: number
    for number, name in enumerate(
        ["January", "February", "March", "April", "May", "June", "July",
         "August", "September", "October", "November", "December"],
        start=1,
    )
}


def cancel_rate(df, condition):
    """Cancellation rate (%) and size for rows where condition is True / False."""
    grouped = df.groupby(condition)["IsCanceled"].agg(["mean", "size"])
    grouped["mean"] = (grouped["mean"] * 100).round(1)
    return grouped.rename(columns={"mean": "cancel_rate_%", "size": "bookings"})


def special_requests_by_booking_life(raw):
    """Mean special requests of canceled bookings, by how much of their life had passed."""
    df = raw.drop_duplicates().copy()
    arrival = pd.to_datetime(dict(
        year=df["ArrivalDateYear"],
        month=df["ArrivalDateMonth"].str.strip().map(MONTHS),
        day=df["ArrivalDateDayOfMonth"],
    ))
    status_date = pd.to_datetime(df["ReservationStatusDate"], format="%m/%d/%Y", errors="coerce")
    booking_date = arrival - pd.to_timedelta(df["LeadTime"], unit="D")

    canceled = df[df["IsCanceled"] == 1].copy()
    life_share = (status_date - booking_date).dt.days / canceled["LeadTime"].replace(0, np.nan)
    canceled["life_share"] = pd.cut(
        life_share.loc[canceled.index], [-0.01, 0.25, 0.5, 0.75, 1.01],
        labels=["0-25%", "25-50%", "50-75%", "75-100%"],
    )
    canceled["lead_time_band"] = pd.cut(canceled["LeadTime"], [0, 30, 90, 180, 800])

    print(f"Canceled bookings (deduplicated): {len(canceled):,}")
    print(canceled.groupby("life_share", observed=True)["TotalOfSpecialRequests"].mean().round(2))
    print("Not canceled:", round(df.loc[df["IsCanceled"] == 0, "TotalOfSpecialRequests"].mean(), 2))
    print("\nSame pattern inside each LeadTime band:")
    print(canceled.pivot_table(index="lead_time_band", columns="life_share",
                               values="TotalOfSpecialRequests", aggfunc="mean",
                               observed=True).round(2))


def main():
    raw = load_raw_data()
    df = clean_data(raw.copy(), task="shared")
    regression = clean_data(raw.copy(), task="regression")

    print("\n=== Rows ===")
    print(f"Raw: {len(raw):,}  duplicates: {raw.duplicated().sum():,}")
    print(f"Cleaned (shared): {len(df):,}  regression: {len(regression):,}  "
          f"removed for ADR <= 0 or > 1000: {len(df) - len(regression):,}")

    print("\n=== ReservationStatus vs IsCanceled ===")
    print(pd.crosstab(df["ReservationStatus"], df["IsCanceled"]))

    print("\n=== AssignedRoomType differs from ReservedRoomType ===")
    print(cancel_rate(df, df["AssignedRoomType"] != df["ReservedRoomType"]))

    print("\n=== BookingChanges >= 1 ===")
    print(cancel_rate(df, df["BookingChanges"] > 0))

    print("\n=== RequiredCarParkingSpaces > 0 (raw data) ===")
    print(cancel_rate(raw, raw["RequiredCarParkingSpaces"] > 0))
    share = (df["RequiredCarParkingSpaces"] > 0).mean() * 100
    print(f"Share of cleaned bookings with parking: {share:.1f}%")

    print("\n=== DepositType ===")
    print(cancel_rate(df, df["DepositType"]))

    print("\n=== Country is PRT ===")
    print(cancel_rate(df, df["Country"] == "PRT"))

    print("\n=== ADR outlier ===")
    print(raw.loc[raw["ADR"] > 1000, ["ADR", "ReservedRoomType", "Adults", "Meal",
                                       "StaysInWeekendNights", "StaysInWeekNights",
                                       "ArrivalDateMonth"]])
    print("Second highest ADR:", sorted(raw["ADR"])[-2])

    print("\n=== TotalOfSpecialRequests by booking life ===")
    special_requests_by_booking_life(raw)


if __name__ == "__main__":
    main()