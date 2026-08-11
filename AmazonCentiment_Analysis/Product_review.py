
#Amazon product Review Sentiment

#Importing pandas and numpy libraries
import pandas as pd
import numpy as np
import seaborn as sns

#Loading the csv files using pandas library
data = pd.read_csv('amazon.csv')
print(data.head())

#Whole information summary on data
data.info()

#Checking for the unique items in asins column
data["asins"].unique()

print("Number of Unique ASINS:" , len(data["asins"].unique()))

#Importing matplotlib library
import matplotlib.pyplot as plt
np.random.seed(7)

#Using Stratified sampling technique we are splitting data
from sklearn.model_selection import StratifiedShuffleSplit
print("Before :{}".format(len(data)))
dataAfter = data.dropna(subset=["reviews.rating"])
# Removing all the Nan values
print("After  :{}".format(len(dataAfter)))
dataAfter["reviews.rating"] = dataAfter["reviews.rating"].astype(int)

#Splitting data using Stratified Sampling.
split = StratifiedShuffleSplit(n_splits=5, test_size=0.2)
for train_index, test_index in split.split(dataAfter,dataAfter["reviews.rating"]):
    start_train = dataAfter.reindex(train_index)
    start_test = dataAfter.reindex(test_index)

#Printing the values of train and test data
print(len(start_train))
print(len(start_test))

#printing the rating of the reviews
print(start_test["reviews.rating"].value_counts()/len(start_test))

#Copying the reviews from start_train
reviews = start_train.copy()
reviews.head()

#printing the info of the dataframe info
print(reviews.info())

#printing the review with grouping of asins and name
print(reviews.groupby("asins")["name"].unique())

#Finding the different names present in the dataset
different_names = reviews[reviews["asins"] =="B00L9EPT8O,B01E6AO69U"]["name"].unique()

#Printing the unique names present in the data
for name in different_names:
    print(name)
print(reviews[reviews["asins"] == "B00L9EPT8O,B01E6AO69U"]["name"].value_counts())

#Finding the mean of the review rating
print(reviews["reviews.rating"].mean())

#We are checking for the entire training set mean value
asins_count_ix = reviews["asins"].value_counts().index
plt.subplots(2,1,figsize=(16,12))
plt.subplot(2,1,1)
reviews["asins"].value_counts().plot(kind="bar", title="ASIN Frequency",color="orange")
plt.subplot(2,1,2)
sns.pointplot(x="asins", y="reviews.rating", order=asins_count_ix, data=reviews)
plt.xticks(rotation=90)
plt.show()

#Defining a function to set the positive negative and neutral
def sentiments(rating):
    if (rating == 5) or (rating == 4):
        return "Positive"
    elif rating == 3:
        return "Neutral"
    elif (rating == 2) or (rating == 1):
        return "Negative"

# Add sentiments to the data
start_train["Sentiment"] = start_train["reviews.rating"].apply(sentiments)
start_test["Sentiment"] = start_test["reviews.rating"].apply(sentiments)

#Printing the outputs
print(start_train["Sentiment"][:20])

