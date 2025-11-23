import pandas as pd

def load_dataset(path="data/transaction_dataset.csv"):
    df = pd.read_csv(path)

    print("\n=== Basic Info ===")
    print(df.info())
    
    print("\n=== Missing Values ===")
    print(df.isnull().sum())

    print("\n=== Label Distribution ===")
    print(df['FLAG'].value_counts())  # dataset may use 'FLAG' or 'Class'
    
    print("\n=== Preview ===")
    print(df.head())

    return df

if __name__ == "__main__":
    df = load_dataset()
