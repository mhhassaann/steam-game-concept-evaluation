# Data

The CSV files are not stored in the repository because of their size.

1. Download `games.csv` (about 414 MB) from Kaggle:
   https://www.kaggle.com/datasets/sibamsamanta07/130k-steam-games-prices-tags-reviews-ccu
2. Run `notebooks/01_data_cleaning_eda.ipynb`. It saves `cleaned_games.csv` (30,149 games), which Notebook 2 uses.

To rebuild the app's charts, put both files in this folder and run `python app/make_assets.py` from the project folder.
