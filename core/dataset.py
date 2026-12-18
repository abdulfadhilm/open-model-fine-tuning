from dataclasses import dataclass

import pandas as pd


@dataclass
class DatasetValidation:
    is_valid: bool
    total_rows: int
    valid_rows: int
    invalid_rows: int
    errors: list[str]


def load_dataset(file_path: str) -> pd.DataFrame:
    path = str(file_path).lower()

    if path.endswith(".csv"):
        return pd.read_csv(file_path)

    if path.endswith(".jsonl"):
        return pd.read_json(file_path, lines=True)

    if path.endswith(".json"):
        return pd.read_json(file_path)

    raise ValueError("Unsupported file format. Use CSV, JSON or JSONL.")


def validate_dataset(
    dataframe: pd.DataFrame,
    instruction_column: str = "instruction",
    response_column: str = "response",
) -> DatasetValidation:
    if dataframe.empty:
        return DatasetValidation(
            is_valid=False,
            total_rows=0,
            valid_rows=0,
            invalid_rows=0,
            errors=["The dataset is empty."],
        )

    required_columns = [instruction_column, response_column]

    missing_columns = [
        column for column in required_columns if column not in dataframe.columns
    ]

    if missing_columns:
        return DatasetValidation(
            is_valid=False,
            total_rows=len(dataframe),
            valid_rows=0,
            invalid_rows=len(dataframe),
            errors=[f"Missing required columns: {', '.join(missing_columns)}"],
        )

    instruction_values = dataframe[instruction_column].astype("string").str.strip()

    response_values = dataframe[response_column].astype("string").str.strip()

    valid_mask = (
        instruction_values.notna()
        & response_values.notna()
        & instruction_values.ne("").fillna(False)
        & response_values.ne("").fillna(False)
    )

    valid_rows = int(valid_mask.sum())
    total_rows = len(dataframe)
    invalid_rows = total_rows - valid_rows

    errors = []

    if invalid_rows:
        errors.append(f"{invalid_rows} rows contain missing or empty required values.")

    return DatasetValidation(
        is_valid=valid_rows == total_rows and total_rows > 0,
        total_rows=total_rows,
        valid_rows=valid_rows,
        invalid_rows=invalid_rows,
        errors=errors,
    )


def prepare_instruction_dataset(
    dataframe: pd.DataFrame,
    instruction_column: str = "instruction",
    response_column: str = "response",
    context_column: str | None = "context",
) -> pd.DataFrame:
    validation = validate_dataset(
        dataframe,
        instruction_column,
        response_column,
    )

    if not validation.is_valid:
        raise ValueError(
            "; ".join(validation.errors) or "No valid dataset records found."
        )

    prepared = dataframe.copy()

    instruction = prepared[instruction_column].astype(str).str.strip()

    if context_column and context_column in prepared.columns:
        context = prepared[context_column].fillna("").astype(str).str.strip()

        prompt = instruction.where(
            context.eq(""),
            instruction + "\n\nContext:\n" + context,
        )
    else:
        prompt = instruction

    result = pd.DataFrame(
        {
            "prompt": prompt,
            "response": (prepared[response_column].astype(str).str.strip()),
        }
    )

    return result.reset_index(drop=True)


def split_dataset(
    dataframe: pd.DataFrame,
    evaluation_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not 0 < evaluation_ratio < 1:
        raise ValueError("Evaluation ratio must be greater than 0 and less than 1.")

    required_columns = ["prompt", "response"]

    if any(column not in dataframe.columns for column in required_columns):
        raise ValueError("Prepared dataset must contain prompt and response columns.")

    prompt_values = dataframe["prompt"].astype("string").str.strip()

    response_values = dataframe["response"].astype("string").str.strip()

    valid_mask = (
        prompt_values.notna()
        & response_values.notna()
        & prompt_values.ne("").fillna(False)
        & response_values.ne("").fillna(False)
    )

    if not valid_mask.all():
        raise ValueError("Cannot split a dataset containing missing or empty values.")

    if len(dataframe) < 2:
        raise ValueError("At least two valid records are required for splitting.")

    shuffled = dataframe.sample(
        frac=1,
        random_state=seed,
    ).reset_index(drop=True)

    evaluation_size = max(
        1,
        round(len(shuffled) * evaluation_ratio),
    )

    evaluation = shuffled.iloc[:evaluation_size].reset_index(drop=True)
    training = shuffled.iloc[evaluation_size:].reset_index(drop=True)

    return training, evaluation
