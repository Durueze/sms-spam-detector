# SMS Spam Detector — UCI SMS Spam Collection

A Streamlit NLP classification app based on the UCI SMS Spam Collection (5,574 messages), following the Tech4Youth capstone reference.

## Project goal
Classify a user-submitted SMS message as `spam` or `ham` (not spam). The app displays the predicted class and its model probability.

## Workflow and models
- Load the UCI dataset and inspect shape, missing values and class balance.
- Split into stratified training and test sets.
- Convert text to numeric features using TF-IDF (lowercase text, Unicode accent handling, unigrams and bigrams).
- Compare Multinomial Naive Bayes and Logistic Regression.
- Evaluate spam-class precision and recall, accuracy and confusion matrix.
- Select the model with the best spam-class F1 score and save the complete TF-IDF/classifier pipeline.

The deployed app loads the saved model; it does not download data or retrain when users open it.

## Files
- `sms_spam_detector.ipynb` — end-to-end notebook
- `train_model.py` — downloads, prepares, trains, evaluates and saves the model
- `streamlit_app.py` — interactive message classifier
- `models/` — generated model and metrics (created after training)
- `requirements.txt` — dependencies

## Run locally
Python 3.10–3.12 is recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python train_model.py
streamlit run streamlit_app.py
```

The first training run needs an internet connection to download the UCI ZIP file. It creates `models/sms_spam_model.joblib` and `models/metrics.json`.

## Deploy on Streamlit Community Cloud
1. Run `python train_model.py` locally and confirm the `models/` folder is created.
2. Push the complete project folder, including `models/`, to a public GitHub repository.
3. In Streamlit Community Cloud, choose the repository and set the app file to `streamlit_app.py`.
4. Deploy and test both a legitimate and a spam-like sample message.

## Dataset
UCI Machine Learning Repository — SMS Spam Collection: https://archive.ics.uci.edu/dataset/228/sms+spam+collection
