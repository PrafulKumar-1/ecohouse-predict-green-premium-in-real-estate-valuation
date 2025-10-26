import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns

# Generate synthetic data
np.random.seed(42)
n_samples = 100

data = {
    'Size (sqft)': np.random.randint(800, 2500, n_samples),
    'Bedrooms': np.random.randint(2, 5, n_samples),
    'Bathrooms': np.random.randint(1, 4, n_samples),
    'Location Score': np.random.rand(n_samples) * 10,
    'Energy Star Certified': np.random.choice([0, 1], n_samples, p=[0.7, 0.3]),
    'Solar Panels': np.random.choice([0, 1], n_samples, p=[0.8, 0.2]),
    'Price': np.zeros(n_samples)  # Initialize price, will be calculated
}

df = pd.DataFrame(data)

# Calculate price based on features
base_price = 50000
df['Price'] = (
    base_price +
    df['Size (sqft)'] * 150 +
    df['Bedrooms'] * 10000 +
    df['Bathrooms'] * 15000 +
    df['Location Score'] * 5000 +
    df['Energy Star Certified'] * 20000 +
    df['Solar Panels'] * 25000 +
    np.random.normal(0, 20000, n_samples)  # Add some noise
)
df['Price'] = df['Price'].clip(50000, 800000) # Ensure prices are within a reasonable range

# Data Exploration (Optional - but good practice)
# print(df.describe())
# sns.pairplot(df)
# plt.show()


# Prepare data for modeling
X = df[['Size (sqft)', 'Bedrooms', 'Bathrooms', 'Location Score', 'Energy Star Certified', 'Solar Panels']]
y = df['Price']

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train a linear regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate the model
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Mean Squared Error: {mse}")
print(f"R-squared: {r2}")

# Analyze the "Green Premium"
green_premium_energy_star = model.coef_[4]
green_premium_solar_panels = model.coef_[5]

print(f"Green Premium (Energy Star Certified): {green_premium_energy_star}")
print(f"Green Premium (Solar Panels): {green_premium_solar_panels}")

# Visualize predictions vs actual
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual Prices vs. Predicted Prices")
plt.show()