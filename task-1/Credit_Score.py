import pandas as pd
import numpy as np
import matplotlib.pyplot as plt 
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix , classification_report

                                        # READING DATASET-----

df = pd.read_csv('German_Credit_Beginner_Friendly.csv')
df = pd.DataFrame(df)

print(df.head())
print(df.tail())

print("\n DF SHAPE =",df.shape)
print('\n DF INFORMATION ')
print(df.info())

print('\n TOTAL COLUMNS NAME :\n')
print(df.columns)

print('\n TOTAL NULL VALUES \n')
print(df.isnull().sum())

df1 = (df['Other Parties'].isnull().sum()/ df.shape[0])*100
df2 = (df['Other Payment Plans'].isnull().sum()/ df.shape[0])*100
print(f'\n null data in Other Parties value in %  = ',df1)
print(f"\n Other Payment Plans value in % =",df2)

                                        # CLEANING THE MISSING DATA -----

print("\n DATASET DATATYPES ...")
print(df.dtypes)

df.drop(columns=['Other Parties', 'Other Payment Plans'], inplace=True)
print('\n  COLUMNS NAME : ', df.columns)
print("\n DF SHAPE =",df.shape)

print(df.isnull().sum())


df.drop_duplicates(inplace= True)
print('\n TOTAL DUPLICATE VALUES')
print(df.duplicated().sum()) 



                                    # ANALYZING -----

print(df['Credit Risk'])
print(df['Credit Risk'].value_counts())
print(df.describe())

categorical_cols = df.select_dtypes(include='object').columns.tolist()
numerical_cols = df.select_dtypes(include='number').columns.tolist()

print("\n Categorical Columns:", categorical_cols)
print("\n Numerical Columns:", numerical_cols)


                                            #  VISUALIZING PATTERNS--------


count1 = df['Credit Risk'].value_counts()

plt.bar(count1.index, count1.values, label=['GOOD CREDIT', " BAD CREDIT"], color=['green','red'])
plt.title("CREDIT RISK DISTRIBUTION")
plt.xlabel("CREDIT RISK")
plt.ylabel("COUNTS")
plt.legend()
plt.show()

plt.hist(df['Age'], bins=10, color='green', edgecolor='black',label="age distribution")
plt.title("AGE DISTRIBUTION")
plt.xlabel("Age")
plt.ylabel("Frequency")
plt.legend()
plt.show()


plt.boxplot(df['Loan Amount'])
plt.show()


plt.figure()
sns.countplot(x='Checking Account', hue='Credit Risk', data=df)
plt.title('Checking Account vs Credit Risk')
plt.xlabel('Checking Account')
plt.ylabel('Count')
plt.show()

plt.figure()
sns.countplot(x='Credit History', hue='Credit Risk', data=df)
plt.title('Credit History vs Credit Risk')
plt.xlabel('Credit History')
plt.ylabel('Count')
plt.show()


plt.figure()
sns.countplot(x='Loan Purpose', hue='Credit Risk', data=df)
plt.title('Loan Purpose vs Credit Risk')
plt.xlabel('Loan Purpose')
plt.ylabel('Count')
plt.show()


plt.figure()
sns.countplot(x='Job', hue='Credit Risk', data=df)
plt.title('Job vs Credit Risk')
plt.xlabel('Job')
plt.ylabel('Count')
plt.show()


plt.figure()
sns.countplot(x='Housing', hue='Credit Risk', data=df)
plt.title('Housing vs Credit Risk')
plt.xlabel('Housing')
plt.ylabel('Count')
plt.show()

                                                    # PREPARING DATA -----

 
print(df.dtypes)
k = df.select_dtypes(include= 'object').columns
print("\n categorical columns  = ", list(k))
print("\n Total categorical columns =", len(k))


                                            #  Encoding----


df["Credit Risk"] = df["Credit Risk"].replace({
    "Good Credit": 1,
    "Bad Credit": 0
})

categorical_cols = [
    'Checking Account',
    'Credit History',
    'Loan Purpose',
    'Savings',
    'Employment Duration',
    'Personal Status',
    'Property',
    'Housing',
    'Job',
    'Telephone',
    'Foreign Worker'
                    ]

df = pd.get_dummies(
    df,
    columns=categorical_cols,
    drop_first=True
)

k = df.select_dtypes(include='object').columns
print("\n Remaining categorical columns =", list(k))
print(k)
print("\n",df.shape)
print(df.info())
print(df.isnull().sum().sum())

print(df['Credit Risk'].unique())
print(df['Credit Risk'].sum())

X = df.drop("Credit Risk", axis=1)
y = df["Credit Risk"]
print('\n X SHAPE = ', X.shape)
print('\n Y SHAPE = ', y.shape)

                                        #  TRAINING AND TESTING ----


X_train, X_test, y_train, y_test = train_test_split(
    X, 
    y, 
    test_size=0.3, 
    random_state=42
)


print("\nTraining data:", X_train.shape)
print("\nTesting data :", X_test.shape)

print("\nTraining target:", y_train.shape)
print("\nTesting target :", y_test.shape)

                                        # MODEL----

model = LogisticRegression()

model.fit(X_train , y_train)
print('\n MODEL = ', model)
print("\n MODEL SCORE...")
print(model.score(X_train , y_train))

print("\n MODEL PREDICTION....\n ")
print(model.predict(X_train))
print("\ntotal predict score :")
print(model.predict(X_train).sum())

y_predect = model.predict(X_test)

accuracy = accuracy_score(y_test, y_predect)
print("\nTesting Accuracy:", accuracy)

Matrix = confusion_matrix(y_test , y_predect)
print('MATRIX = ', Matrix)
print("\n CLASSIFICATION REPORT : ")
print(classification_report(y_test , y_predect))

print("\n\t\t\t\t\t\t END OF THIS CODE........")