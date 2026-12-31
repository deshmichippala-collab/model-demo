# Iris Species Classifier

## Run it
Needs Python 3.10 or newer.

    pip install -r requirements.txt
    python train.py
    python app.py

Open the local URL printed in the terminal.

## Model card
**Purpose:** A learning demo that predicts an iris species from four flower measurements.

**Model:** Standard scaling followed by logistic regression (scikit-learn).

**Data:** The Iris dataset bundled with scikit-learn: 150 flowers, 50 per species. 80/20 stratified split, random_state=42.

**Metrics:** Test accuracy 0.933 on 30 flowers.

**Known limitations**
- The dataset is very small, so the accuracy estimate is uncertain.
- It knows only three species. Any other flower is still labelled as one of them.
- Inputs within each allowed range can still form an unrealistic combination, and the model will predict anyway.
- The displayed probability is not a guarantee of correctness.

**Do not use for:** Real botanical identification, scientific research conclusions, or any decision with safety or financial consequences.

## Screenshots
![Valid input](screenshots/valid.png)
![Invalid input](screenshots/invalid.png)

## Live app
Not published.
