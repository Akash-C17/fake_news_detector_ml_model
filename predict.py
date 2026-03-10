import pickle

model = pickle.load(open("model.pkl","rb"))
vectorizer = pickle.load(open("vectorizer.pkl","rb"))

news = input("Enter news text: ")

news_vec = vectorizer.transform([news])

prediction = model.predict(news_vec)
prob = model.predict_proba(news_vec)

print("Prediction:", prediction)
print("Probability:", prob)

if prediction[0] == 1:
    print("Real News")
else:
    print("Fake News")