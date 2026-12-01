import pandas as pd

# Local copy downloaded by download_ASLG-PC12.py
file_path = "/home/mechcam/text-to-sign/data/unlock-the-power-of-english-asl-with-aslg-pc12-c/versions/2/train.csv"

df = pd.read_csv(file_path)

print("First 5 records:", df.head())
