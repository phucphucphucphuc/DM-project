import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

print("Loading dataset...")
df = pd.read_csv('heart_disease.csv')
print(f"Original shape: {df.shape}")

# Basic cleaning
print("Cleaning data...")
# Drop duplicates if any
df = df.drop_duplicates()

# Fill missing values if any
for col in df.columns:
    if df[col].dtype in [np.float64, np.int64]:
        df[col] = df[col].fillna(df[col].mean())
    else:
        df[col] = df[col].fillna(df[col].mode()[0])

print(f"Shape after cleaning: {df.shape}")

# Split into train and test
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['Heart Disease Status'] if 'Heart Disease Status' in df.columns else None)

train_df.to_csv('code/train.csv', index=False)
test_df.to_csv('code/test.csv', index=False)
print("Saved train.csv and test.csv")

# Convert to ARFF format for Weka
def convert_to_arff(dataframe, filename):
    with open(filename, 'w') as f:
        f.write("@relation heart_disease\n\n")
        for col in dataframe.columns:
            # Clean column name for ARFF
            col_name = f'"{col}"'
            if dataframe[col].dtype in [np.float64, np.int64]:
                f.write(f"@attribute {col_name} numeric\n")
            else:
                unique_vals = dataframe[col].unique()
                vals_str = ",".join([f'"{val}"' for val in unique_vals])
                f.write(f"@attribute {col_name} {{{vals_str}}}\n")
        
        f.write("\n@data\n")
        for _, row in dataframe.iterrows():
            vals = []
            for val in row:
                if pd.isna(val):
                    vals.append("?")
                elif isinstance(val, (int, float, np.number)):
                    vals.append(str(val))
                else:
                    vals.append(f'"{val}"')
            f.write(",".join(vals) + "\n")

convert_to_arff(train_df, 'code/train.arff')
convert_to_arff(test_df, 'code/test.arff')
print("Saved train.arff and test.arff")
