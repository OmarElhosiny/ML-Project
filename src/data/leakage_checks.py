"""Compute every number used as evidence in reports/leakage_audit.md.

The functions return tables, so the Streamlit app can plot them.
Run from the command line to print them:  python -m src.data.leakage_checks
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


def load_audit_data():
    """Raw data, shared cleaned data and regression data (same cleaning as the models)."""
    raw = load_raw_data()
    df = clean_data(raw.copy(), task="shared")
    regression = clean_data(raw.copy(), task="regression")
    return raw, df, regression


def cancel_rate(df, condition):
    """Cancellation rate (%) and size for rows where condition is True / False."""
    grouped = df.groupby(condition)["IsCanceled"].agg(["mean", "size"])
    grouped["mean"] = (grouped["mean"] * 100).round(1)
    return grouped.rename(columns={"mean": "cancel_rate_%", "size": "bookings"})


def row_counts(raw, df, regression):
    """Rows before and after cleaning."""
    return {
        "raw": len(raw),
        "duplicates": int(raw.duplicated().sum()),
        "cleaned": len(df),
        "regression": len(regression),
        "removed_for_adr": len(df) - len(regression),
    }


def indirect_leakage_checks(raw, df):
    """Cancel rate with / without each value recorded after booking, in one table."""
    checks = {
        "Assigned room differs from reserved room": cancel_rate(
            df, df["AssignedRoomType"] != df["ReservedRoomType"]),
        "At least one booking change": cancel_rate(df, df["BookingChanges"] > 0),
        "Parking requested (raw data)": cancel_rate(raw, raw["RequiredCarParkingSpaces"] > 0),
    }
    rows = []
    for check, table in checks.items():
        for value, row in table.iterrows():
            rows.append({
                "check": check,
                "group": "Yes" if value else "No",
                "cancel_rate_%": row["cancel_rate_%"],
                "bookings": int(row["bookings"]),
            })
    return pd.DataFrame(rows)


def adr_outlier(raw):
    """Bookings with ADR above 1000, and the second highest ADR in the data."""
    outliers = raw.loc[raw["ADR"] > 1000, ["ADR", "ReservedRoomType", "Adults", "Meal",
                                           "StaysInWeekendNights", "StaysInWeekNights",
                                           "ArrivalDateMonth"]]
    return outliers, sorted(raw["ADR"])[-2]


def special_requests_by_booking_life(raw):
    """Mean special requests of canceled bookings, by how much of their life had passed.

    Returns (by_life, not_canceled, by_band, n_canceled).
    """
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

    by_life = canceled.groupby("life_share", observed=True)["TotalOfSpecialRequests"].mean().round(2)
    not_canceled = round(df.loc[df["IsCanceled"] == 0, "TotalOfSpecialRequests"].mean(), 2)
    by_band = canceled.pivot_table(index="lead_time_band", columns="life_share",
                                   values="TotalOfSpecialRequests", aggfunc="mean",
                                   observed=True).round(2)
    return by_life, not_canceled, by_band, len(canceled)


def main():
    raw, df, regression = load_audit_data()

    counts = row_counts(raw, df, regression)
    print("\n=== Rows ===")
    print(f"Raw: {counts['raw']:,}  duplicates: {counts['duplicates']:,}")
    print(f"Cleaned (shared): {counts['cleaned']:,}  regression: {counts['regression']:,}  "
          f"removed for ADR <= 0 or > 1000: {counts['removed_for_adr']:,}")

    print("\n=== ReservationStatus vs IsCanceled ===")
    print(pd.crosstab(df["ReservationStatus"], df["IsCanceled"]))

    print("\n=== Values recorded after booking ===")
    print(indirect_leakage_checks(raw, df).to_string(index=False))
    share = (df["RequiredCarParkingSpaces"] > 0).mean() * 100
    print(f"Share of cleaned bookings with parking: {share:.1f}%")

    print("\n=== DepositType ===")
    print(cancel_rate(df, df["DepositType"]))

    print("\n=== Country is PRT ===")
    print(cancel_rate(df, df["Country"] == "PRT"))

    print("\n=== ADR outlier ===")
    outliers, second = adr_outlier(raw)
    print(outliers)
    print("Second highest ADR:", second)

    print("\n=== TotalOfSpecialRequests by booking life ===")
    by_life, not_canceled, by_band, n_canceled = special_requests_by_booking_life(raw)
    print(f"Canceled bookings (deduplicated): {n_canceled:,}")
    print(by_life)
    print("Not canceled:", not_canceled)
    print("\nSame pattern inside each LeadTime band:")
    print(by_band)


if __name__ == "__main__":
    main()