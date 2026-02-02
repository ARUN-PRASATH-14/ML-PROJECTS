# --------------------------------------------
# Study Hours vs Exam Score Prediction
# Machine Learning using Linear Regression
# --------------------------------------------

# 1. Import required libraries
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# 2. Load the dataset
df = pd.read_csv("study_hours.csv")

# Display first few rows
print("Dataset Preview:")
print(df.head())

# 3. Prepare the data
# X -> Input feature (Hours Studied)
# y -> Target variable (Exam Score)
X = df[["Hours_Studied"]]
y = df["Score"]

# 4. Train the Linear Regression model
model = LinearRegression()
model.fit(X, y)

# 5. Make a prediction for a new value
hours = [[7.5]]
predicted_score = model.predict(hours)

print(f"\nPredicted Score for {hours[0][0]} hours of study: {predicted_score[0]:.2f}")

# 6. Visualize the results
plt.scatter(df["Hours_Studied"], df["Score"], color="blue", label="Actual Data")
plt.plot(df["Hours_Studied"], model.predict(X), color="red", label="Regression Line")

plt.xlabel("Hours Studied")
plt.ylabel("Exam Score")
plt.title("Study Hours vs Exam Score Prediction")
plt.legend()
plt.show()
