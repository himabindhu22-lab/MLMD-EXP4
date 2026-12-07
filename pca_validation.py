import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
print("DATA VALIDATION AND DIMENSIONALITY REDUCTION")
print("_"*50)
file_path="input_data.csv"
try:
  df=pd.read_csv(file_path)
  print("\nDataset loaded successfully!")
except FileNotFoundError:
  print("\nError:Dataset file not found!")
  print("Please place input_data.csv in the project floder.")
  raise SystemExit
  print(\nOriginal Dataset:")
  print(
