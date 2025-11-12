from transformers import pipeline

print("🤖 Welcome to the Sentiment Analysis Project!")
print("This program uses a Hugging Face model to classify text as Positive or Negative.")
print("-------------------------------------------------------------")

classifier = pipeline("sentiment-analysis")

while True:
    text = input("\nEnter a sentence to analyze (or type 'exit' to quit): ")

    if text.lower() == "exit":
        print("Chatbot: Goodbye! 👋")
        break

    result = classifier(text)[0]
    label = result['label']
    score = result['score']

    print(f"\nSentiment: {label}")
    print(f"Confidence Score: {score:.2f}")
