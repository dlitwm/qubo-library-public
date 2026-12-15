def get_gurobi_log_array(path, file_name):
    """
    Parses a Gurobi log file and extracts relevant information into an array.

    Parameters
    ----------
    path : str
        The directory path where the log file is located.
    file_name : str
        The name of the log file to be parsed.

    Returns
    -------
    list of list
        A list of lists where each sublist contains the following elements:
        ["Incumbent", "BestBd", "Gap", "It/Node", "Time"].
    """
    gurobi_log = [["Incumbent", "BestBd", "Gap", "It/Node", "Time"]]
    start = False
    with open(f"{path}{file_name}", "r") as f:
        lines = f.readlines()
        for line in lines:
            if "Expl" in line and "Unexpl" in line and "Incumbent" in line:
                start = True
                continue
            if "Cutting planes" in line or "Explored" in line:
                break
            if start:
                if line != "\n":
                    # split by multiple spaces
                    line = " ".join(line.split())
                    line_array = line.split(" ")
                    line_array[-1] = int(line_array[-1].replace("s", ""))
                    for entry in line_array:
                        if entry != "-":
                            try:
                                line_array[line_array.index(entry)] = float(entry)
                            except ValueError:
                                pass
                    gurobi_log.append(line_array[-5:-1] + [line_array[-1]])
    return gurobi_log


def _coerce_float(value):
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        cleaned = value.strip().replace("%", "")
        if cleaned in {"", "-"}:
            return None
        try:
            return float(cleaned)
        except ValueError:
            return None
    return None


def get_gurobi_time_for_value(log_array: list, value: float, sense="min"):
    """
    Get the time from the Gurobi log array when a certain value is reached.

    Parameters
    ----------
    log_array : list
        A list of lists where each sublist contains log information. The first element of each sublist is the value to compare, and the last element is the time.
    value : float
        The value to compare against the log values.
    sense : str, optional
        The sense of the comparison, either "min" or "max". Default is "min".

    Returns
    -------
    float or None
        The time when the specified value is reached according to the sense. Returns None if the value is not reached.
    """
    for i in range(1, len(log_array)):
        incumbent = _coerce_float(log_array[i][0])
        if incumbent is None:
            continue
        if sense == "min":
            if incumbent <= value:
                return log_array[i][-1]
        elif sense == "max":
            if incumbent >= value:
                return log_array[i][-1]
    return None


def get_gurobi_value_for_time(log_array: list, time: float):
    """
    Retrieve the Gurobi value from a log array at a specific time.
    Parameters
    ----------
    log_array : list
        A list of lists where each sublist contains values, with the last element being the time.
    time : float
        The specific time at which to retrieve the Gurobi value.
    Returns
    -------
    float
        The Gurobi value corresponding to the specified time. If the exact time is not found,
        the function returns the value from the closest previous time.
    """

    previous_value = None
    for i in range(1, len(log_array)):
        incumbent = _coerce_float(log_array[i][0])
        if incumbent is None:
            continue
        if log_array[i][-1] == time:
            return incumbent
        elif log_array[i][-1] > time:
            return previous_value
        previous_value = incumbent
    return previous_value
