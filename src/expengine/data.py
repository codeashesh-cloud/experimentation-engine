import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data"
CSV_PATH = DATA_DIR / "criteo.csv.gz"
PARQUET_PATH = DATA_DIR / "criteo.parquet"

def build_parquet():

    """Convert the CSV dataset into a Parquet file."""
    dtype_dict={}

    for i in range(12):
        dtype_dict[f"f{i}"] = "float32"

    for col in ["treatment", "conversion", "visit", "exposure"]:
        dtype_dict[col] = "int8"
        
    df=pd.read_csv(CSV_PATH, dtype=dtype_dict,engine="pyarrow")
    df.to_parquet(PARQUET_PATH)


def load(sample=False, seed=42):
    """Load the full dataset or a random 10% sample."""

    if not PARQUET_PATH.exists():
        build_parquet()

    df = pd.read_parquet(PARQUET_PATH)

    if sample:
        df = df.sample(frac=0.1, random_state=seed)

    return df

def validate(df):
    """Raise ValueError if the data breaks any rule from the Criteo paper."""

    expected_columns=[f"f{i}" for i in range(12)] + ["treatment", "conversion", "visit", "exposure"]
    if list(df.columns)!=expected_columns:
        raise ValueError(f"Unexpected columns: {list(df.columns)}")

    for col in ["treatment", "conversion", "visit", "exposure"]:
        if not df[col].isin([0, 1]).all():
            raise ValueError(f"{col} contains values other than 0 or 1.")

    controls=df[df["treatment"]==0]
    n_exposed=(controls["exposure"]==1).sum()
    if n_exposed>0:
        raise ValueError(f"{n_exposed} control users have exposure = 1.")

    invalid_rows=df[(df["conversion"]==1) & (df["visit"]==0)]
    n_invalid=len(invalid_rows)
    if n_invalid>0:
        raise ValueError(f"{n_invalid} users converted without visiting.")