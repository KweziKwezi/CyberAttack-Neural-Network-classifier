# Network Attack Classifier

Neural network that classifies network requests as attack or benign, with a Streamlit app.

## Results (test set, 2,000 rows, 80 attacks)
- ROC-AUC: 0.84
- PR-AUC: 0.27
- Attack recall: 66%, precision: 16% (threshold 0.5)

Dataset appears synthetic, so results may not transfer to real traffic.

## Run locally
    pip install -r requirements.txt
    streamlit run app.py

## Files
- `NeuralNetworkPrediction.ipynb`: training and evaluation
- `app.py`: Streamlit app
- `attack_model.keras`, `preprocessor.joblib`: trained model and preprocessing