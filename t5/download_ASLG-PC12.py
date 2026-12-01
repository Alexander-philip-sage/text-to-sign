import kagglehub
from kagglehub import KaggleDatasetAdapter
import os

# Download latest version
path = kagglehub.dataset_download("thedevastator/unlock-the-power-of-english-asl-with-aslg-pc12-c")

print("Path to dataset files:", path)


