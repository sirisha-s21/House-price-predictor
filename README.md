# Indian House Price Predictor

## Description
A simple Machine Learning + Tkinter GUI project that predicts house prices in India (Bengaluru dataset).

## Requirements
- Python 3.x
- pandas
- scikit-learn
- tkinter (comes with Python)

## Setup & Run
1. Download dataset from Kaggle:
   https://www.kaggle.com/datasets/amitabhajoy/bengaluru-house-price-data

2. Save the dataset as `bengaluru_house_prices.csv` in the same folder.

3. Run the project:
   ```bash
   pip install pandas scikit-learn
   python indian_house_price_predictor.py
   ```

4. Enter:
   - Area (sq.ft)
   - Number of Rooms
   - Location (from dropdown)

5. Get the **Predicted Price in ₹ Lakhs**.

## Notes
- This project uses **Linear Regression** for prediction.
- You can expand it by adding more features from the dataset (bathrooms, BHK, etc.).
