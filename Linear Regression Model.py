#Simple Linear Regression Model

from sklearn.datasets import fetch_california_housing
# sklearn is the python library for machine learning
# datasets is a part of that library containing tools for accessing datasets
# fetch_california_housing is a function that loads the California Housing dataset.

housing = fetch_california_housing(as_frame=True)
# This calls the function and stores its result in a variable called housing
# The argument as_frame=True tells Python to provide the data in a pandas DataFrame format.
# A DataFrame is essentially a table, with rows and columns, similar to an Excel spreadsheet.
# You would generally use Pandas DataFrames because they make your data easier to understand, 
# organise and manipulate, especially when working with datasets containing different characteristics.

df = housing.frame
# .frame retrieves the full table of data. We store this table in a variable called df

from sklearn.model_selection import train_test_split
# This imports a function called train_test_split, which allows us to divide our dataset into two groups.

X = df.drop(columns=["MedHouseVal"])
# This creates a new table called X, containing all the columns except MedHouseVal
y = df["MedHouseVal"]
# This creates a variable called y containing the actual house values.

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
# splitting our dataset into two groups:
# test_size=0.2 — means 20% of observations are placed in the testing set. The other 80% go into the training set.
# random_state=42 — makes the random split reproducible. Every time you run the code, you get the same split.(the same data goes into the 80%)
# this means can test different models on the same data

from sklearn.linear_model import LinearRegression
# This imports the linear regression model from sklearn.

model = LinearRegression()
# This creates a linear regression model and stores it in the variable model.
# At this stage, the model hasn't learned anything yet.

model.fit(X_train, y_train)
# .fit() trains the model.


predictions = model.predict(X_test)
# Now we're testing the model.

print("Predicted values:", predictions[:5])
# This prints the first five predictions.
print("Actual values:", y_test.iloc[:5].values)
# This prints the first five actual house values from the testing set.

from sklearn.metrics import mean_absolute_error, r2_score
# mean_absolute_error measures the average absolute prediction error.
# r2_score measures how much better the model performs than a simple baseline that always predicts the mean test-set value, using squared errors.

mae = mean_absolute_error(y_test, predictions)
# This calculates the Mean Absolute Error (MAE).

r2 = r2_score(y_test, predictions)
# This calculates the \(R^2\) score.
# If R^2 is 0.576 then Tthis means it reduces the total squared prediction error by approximately 57.6% compared with that baseline.

print("Mean Absolute Error: $", round(mae * 100000, 2))
print("R² Score:", round(r2, 3))
# mae * 100000 converts the error from the dataset's units into dollars.
# round(..., 2) rounds the result to two decimal places.