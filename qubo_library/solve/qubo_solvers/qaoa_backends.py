from qiskit.providers.fake_provider import GenericBackendV2


class RymaxBackend(GenericBackendV2):
    """Build Backend with Gates from Rymax

    Parameters
    ----------
    GenericBackendV2 : BackendV2
        Backend Superclass
    """

    def __init__(self, coupling_map=None, num_qubits=20):
        gates = ["rx", "ry", "rz", "x", "y", "z", "h", "cx", "cz"]

        if coupling_map is None:
            coupling_map = build_coupling_map(num_qubits)

        super().__init__(
            num_qubits=num_qubits,
            coupling_map=coupling_map,
            calibrate_instructions=True,
            seed=42,
            basis_gates=gates,
        )


def build_coupling_map(num_qubits, name="complete"):
    """Build a coupling map for a given number of qubits. The coupling map can be complete, linear, or grid.

    Parameters
    ----------
    num_qubits : int
        The number of qubits in the quantum device.
    name : str, optional
        The type of coupling map to build. Options are "complete", "linear", or "grid".
        Defaults to "complete".

    Returns
    -------
    set
        A set of tuples representing the coupling map, where each tuple (i, j) indicates
        a connection between qubit i and qubit j. All coupling maps are bidirectional.

    Raises
    ------
    ValueError
        If the provided name is not one of the supported types: "complete", "linear", or "grid".
    """

    coupling_map = set()

    if name == "complete":
        for i in range(num_qubits):
            for j in range(i + 1, num_qubits):
                coupling_map.add((i, j))
                coupling_map.add((j, i))

    elif name == "linear":
        for i in range(num_qubits - 1):
            coupling_map.add((i, i + 1))
            coupling_map.add((i + 1, i))

    elif name == "grid":
        n = int(num_qubits**0.5)
        for i in range(n):
            for j in range(n - 1):
                coupling_map.add((i * n + j, i * n + j + 1))
                coupling_map.add((i * n + j + 1, i * n + j))
                coupling_map.add((j * n + i, (j + 1) * n + i))
                coupling_map.add(((j + 1) * n + i, j * n + i))

    else:
        raise ValueError(f"Invalid coupling map name: {name}")
    return coupling_map
