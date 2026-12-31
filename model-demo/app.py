import math
import gradio as gr
import joblib

model = joblib.load("model.joblib")
CLASSES = ["setosa", "versicolor", "virginica"]
# Name and allowed range (cm), taken from the training data
FIELDS = [("Sepal length", 4.3, 7.9), ("Sepal width", 2.0, 4.4),
          ("Petal length", 1.0, 6.9), ("Petal width", 0.1, 2.5)]


def predict(*texts):
    values = []
    for text, (name, low, high) in zip(texts, FIELDS):
        try:
            value = float(text)
        except (TypeError, ValueError):
            return f"{name}: please enter a number, for example {low}."
        if not math.isfinite(value) or not low <= value <= high:
            return f"{name}: enter a value from {low} to {high} cm."
        values.append(value)
    probs = model.predict_proba([values])[0]
    best = probs.argmax()
    return f"Prediction: {CLASSES[best]} (model probability {probs[best]:.0%})"


gr.Interface(
    fn=predict,
    inputs=[gr.Textbox(label=f"{n} (cm, {lo} to {hi})") for n, lo, hi in FIELDS],
    outputs=gr.Textbox(label="Result"),
    title="Iris Species Classifier",
    flagging_mode="never",
).launch()
