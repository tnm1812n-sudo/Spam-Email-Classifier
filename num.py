import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


st.title("📧 Spam Mail Classifier")


data_dict = {
    'Category': [
        'ham', 'spam', 'ham', 'spam', 'ham', 'spam', 'ham', 'spam'
    ],
    'Message': [
        'Hey, are we still meeting today?',
        'Congratulations! You have won a free lottery ticket',
        'Please review the attached document',
        'Win cash now!!! Click here',
        'Let’s catch up over lunch tomorrow',
        'Exclusive offer just for you, claim now',
        'Can you send me the report?',
        'You have been selected for a prize reward'
    ]
}

df = pd.DataFrame(data_dict)

data = df.where((pd.notnull(df)), '')

data.loc[data['Category'] == 'spam', 'Category'] = 0
data.loc[data['Category'] == 'ham', 'Category'] = 1


X = data['Message']
Y = data['Category']

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=3
)


vectorizer = TfidfVectorizer(min_df=1, stop_words='english', lowercase=True)

X_train_features = vectorizer.fit_transform(X_train)
X_test_features = vectorizer.transform(X_test)

Y_train = Y_train.astype('int')
Y_test = Y_test.astype('int')


model = LogisticRegression()
model.fit(X_train_features, Y_train)

input_mail = st.text_area("Enter your email message:")

if st.button("Classify"):
    input_data_features = vectorizer.transform([input_mail])
    prediction = model.predict(input_data_features)

    if prediction[0] == 1:
        st.success("✅ This is a HAM mail (Not Spam)")
    else:
        st.error("🚫 This is a SPAM mail")