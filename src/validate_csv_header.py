def validate_csv_header(header, expected_columns):
    """Check that a CSV header contains each expected column exactly once.

    Parameters
    ----------
    header : list of str
        Column names read from the CSV, in file order.
    expected_columns : set of str
        Column names required by the input schema.

    Returns
    -------
    list of str
        The validated column names in their original order.

    Raises
    ------
    ValueError
        If the header has missing, unexpected, or repeated column names.
    """
    actual_columns = set(header)
    missing = expected_columns - actual_columns
    unexpected = actual_columns - expected_columns

    if missing:
        raise ValueError(f"Invalid CSV header. Missing: {sorted(missing)}.")

    if unexpected:
        raise ValueError(f"Invalid CSV header. Unexpected: {sorted(unexpected)}.")

    if len(header) != len(expected_columns):
        raise ValueError(
            "Invalid CSV header. Each expected column must appear exactly once."
        )

    return header
