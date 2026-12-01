import pandas as pd
from scipy.stats import f_oneway


df = pd.read_csv("../data/cleaned_house_rent.csv")

furnished = df[
    df["Furnishing Status"] == "Furnished"
]["Rent"]

semi_furnished = df[
    df["Furnishing Status"] == "Semi-Furnished"
]["Rent"]

unfurnished = df[
    df["Furnishing Status"] == "Unfurnished"
]["Rent"]

f_statistic, p_value = f_oneway(
    furnished,
    semi_furnished,
    unfurnished
)

print("ANOVA Test Results")
print("-" * 30)
print(f"F Statistic: {f_statistic:.4f}")
print(f"P Value: {p_value:.6f}")

if p_value < 0.05:
    print(
        "Reject H0: Furnishing status significantly affects rent."
    )
else:
    print(
        "Fail to Reject H0: Furnishing status does not significantly affect rent."
    )