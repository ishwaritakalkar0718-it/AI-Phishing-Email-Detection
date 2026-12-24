import pandas as pd
import os

# Load the original dataset
data = pd.read_csv("CEAS_08_small.csv")

print("Original Dataset Shape:", data.shape)
print("Original File Size: {:.2f} MB".format(os.path.getsize("CEAS_08_small.csv") / (1024 * 1024)))

# -----------------------------------------
# Reduce dataset size
# Change n if you want a different size
# -----------------------------------------
reduced_data = data.sample(n=2000, random_state=42)

# Save reduced dataset
reduced_data.to_csv("CEAS_08_small.csv", index=False)

print("\nReduced Dataset Shape:", reduced_data.shape)
print("Reduced File Size: {:.2f} MB".format(os.path.getsize("CEAS_08_small.csv") / (1024 * 1024)))

print("\nReduced dataset saved successfully as 'CEAS_08_small.csv'")