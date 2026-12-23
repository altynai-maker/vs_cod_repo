
import numpy as np
import pandas as pd


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()

    # 1. wage -> log_wage
    data["log_wage"] = np.log(data["wage"])

    # 2. gender мен union -> 0/1
    data["gender"] = data["gender"].map({"male": 0, "female": 1})
    data["union"] = data["union"].map({"no": 0, "yes": 1})

    # 3. education пен age -> _z стандарттау
    for col in ["education", "age"]:
        data[f"{col}_z"] = (data[col] - data[col].mean()) / data[col].std()

    # 4. occupation -> One-Hot (drop_first=True)
    dummies = pd.get_dummies(data["occupation"], drop_first=True, dtype=int)
    data = pd.concat([data, dummies], axis=1)

    # 5. Артық бастапқы бағандарды алып тастау
    drop_cols = ["wage", "education", "age", "occupation"]
    return data.drop(columns=drop_cols).copy()