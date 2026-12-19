from src.data.load import load_raw_data


def audit_data(df):
    print("\nData Types:")
    print(df.dtypes)

    print("\nDuplicate Rows:")
    print(df.duplicated().sum())

    # Count unique values in each column to understand feature cardinality
    # if changed to false the missing values willbe counted as value
    print("\nCardinality:")
    print(df.nunique())

    print("\nSuspicious Values:")
    print("Negative LeadTime:", (df["LeadTime"] < 0).sum())
    # Average Daily Rate
    print("Negative ADR:", (df["ADR"] < 0).sum())

    # Count bookings with zero total guests, treating missing children as zero 
    print("Zero Guests:", (
        (df["Adults"] + df["Children"].fillna(0) + df["Babies"]) == 0
    ).sum())

    # Identify bookings with negative weekday or weekend nights
    print("Negative Nights:", (
        (df["StaysInWeekendNights"] < 0) |
        (df["StaysInWeekNights"] < 0)
    ).sum())

    # Detect invalid cancellation labels outside the allowed values 0 and 1
    print("Invalid IsCanceled:", (
        ~df["IsCanceled"].isin([0, 1])
    ).sum())

    print("\nADR and LeadTime Outliers:")

    for col in ["ADR", "LeadTime"]:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)

        IQR = Q3 - Q1

        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR

        outliers = df[(df[col] < lower) | (df[col] > upper)]

        print("\nColumn:", col)
        print("Minimum:", df[col].min())
        print("Maximum:", df[col].max())
        print("Lower Bound:", lower)
        print("Upper Bound:", upper)
        print("Outliers:", len(outliers))

    print("\nDuplicate Investigation:")
    print("Total Rows:", len(df))
    print("Duplicate Rows:", df.duplicated().sum())
    print("Unique Rows:", len(df.drop_duplicates()))

    return df


if __name__ == "__main__":
    df = load_raw_data()
    audit_data(df)