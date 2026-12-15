import math
import random

import networkx as nx
import numpy as np
from qubo_library.benchmark.benchmark_graphs import (
    chimera_pos_broken_bipartite,
    complete_bimodal_iid,
    complete_circulant_two_level,
    complete_frustrated_triangles,
    complete_hierarchical,
    complete_lognormal_iid,
    lexico_blowup_pos_adj,
    planted_bisection_pos_adj,
    random_regular_pos_adj,
    torus_pos_with_diagonals_adj,
)
from qubo_library.enums.parameters import (
    ContainerSchedulingParameter,
    DummyParameter,
    GeneralQUBOParameter,
    MaximumCutParameter,
    MaximumIndependentSetParameter,
    PortfolioOptimizationParameter,
    VehicleRoutingParameter,
)


def generate_grid_independent_set_instance(n: int) -> dict:
    """
    Generates an instance of MIS of a N x N grid graph.

    Parameters
    ----------
    n : int
        _description_

    Returns
    -------
    dict
        The parameter dictionary of the instance.
    """

    G = nx.grid_2d_graph(n, n)
    adjacency_matrix = nx.to_numpy_matrix(G)
    print(adjacency_matrix)
    model_parameters = {
        MaximumIndependentSetParameter.ADJACENCYMATRIX.value: adjacency_matrix
    }
    return model_parameters


def generate_random_maximum_cut_instance(
    n: int, wmin=0.0, wmax=1.0, z: float = 0.2, seed: int | None = None
) -> dict:
    """
    Generates a random max cut instance.

    Parameters
    ----------
    n : int
        Size of the instance, which is the number of nodes of G.
    z : float, optional
        Average percentage of entries set to zero in the adjacency matrix of G, by default 0.2
    seed : int | None, optional
        Per-instance seed for append-stable reproducibility. If None, the global
        NumPy RNG state is used.

    Returns
    -------
    dict
        The parameter dictionary of the instance.
    """
    assert 0 <= z <= 1, "Zero Parameter z must lie in [0, 1]"
    np_rng = np.random.default_rng(seed) if seed is not None else None
    weighted_adjacency_matrix = (
        np_rng.random(size=(n, n))
        if np_rng is not None
        else np.random.random(size=(n, n))
    )
    weighted_adjacency_matrix = wmin + (wmax - wmin) * weighted_adjacency_matrix
    for i in range(n):
        weighted_adjacency_matrix[i, i] = 0
    for i in range(n):
        for j in range(i, n):
            if (np_rng.random() if np_rng is not None else np.random.rand()) < z:
                weighted_adjacency_matrix[i, j] = 0
            weighted_adjacency_matrix[j, i] = weighted_adjacency_matrix[i, j]
    model_parameters = {
        MaximumCutParameter.WEIGHTEDADJACENCYMATRIX.value: weighted_adjacency_matrix
    }
    return model_parameters


def generate_complete_weighted_maxcut_instance(
    n: int,
    scheme: str = "hierarchical",
    wmin: float = 0.0,
    wmax: float = 1.0,
    seed: int | None = None,
    **kwargs,
) -> dict:
    if scheme == "bimodal_iid":
        W = complete_bimodal_iid(n, wmin=wmin, wmax=wmax, seed=seed, **kwargs)
    elif scheme == "lognormal_iid":
        W = complete_lognormal_iid(n, wmin=wmin, wmax=wmax, seed=seed, **kwargs)
    elif scheme == "circulant_two_level":
        W = complete_circulant_two_level(n, wmin=wmin, wmax=wmax, seed=seed, **kwargs)
    elif scheme == "hierarchical":
        W = complete_hierarchical(n, wmin=wmin, wmax=wmax, seed=seed, **kwargs)
    elif scheme == "frustrated_triangles":
        W = complete_frustrated_triangles(n, wmin=wmin, wmax=wmax, seed=seed, **kwargs)
    else:
        raise ValueError(f"Unbekanntes scheme: {scheme}")
    return {MaximumCutParameter.WEIGHTEDADJACENCYMATRIX.value: W}


def generate_random_torus_maximum_cut_instance(
    n: int, wmin: float = 0.0, wmax: float = 1.0, seed: int | None = None
) -> dict:
    """
    Generates a random torus max cut instance.

    Parameters
    ----------
    n : int
        Size of the instance, which is the number of nodes of G.
    wmin : float, optional
        Minimum weight of the edges, by default 0.0
    wmax : float, optional
        Maximum weight of the edges, by default 1.0
    seed : int | None, optional
        Per-instance seed for append-stable reproducibility. If None, the global
        NumPy RNG state is used.

    Returns
    -------
    dict
        The parameter dictionary of the instance.
    """
    W, _ = torus_pos_with_diagonals_adj(n=n, wmin=wmin, wmax=wmax, seed=seed)
    model_parameters = {MaximumCutParameter.WEIGHTEDADJACENCYMATRIX.value: W}
    return model_parameters


def generate_random_regular_maximum_cut_instance(
    n: int, d: int = 3, wmin: float = 0.0, wmax: float = 1.0, seed: int | None = None
) -> dict:
    """
    Generates a random regular max cut instance.

    Parameters
    ----------
    n : int
        Size of the instance, which is the number of nodes of G.
    d : int, optional
        Degree of each node, by default 3
    wmin : float, optional
        Minimum weight of the edges, by default 0.0
    wmax : float, optional
        Maximum weight of the edges, by default 1.0
    seed : int | None, optional
        Per-instance seed for append-stable reproducibility. If None, the global
        NumPy RNG state is used.

    Returns
    -------
    dict
        The parameter dictionary of the instance.
    """
    W, _ = random_regular_pos_adj(
        n=n, d=d, wmin=wmin, wmax=wmax, seed=seed, forbid_bipartite=True
    )
    model_parameters = {MaximumCutParameter.WEIGHTEDADJACENCYMATRIX.value: W}
    return model_parameters


def generate_random_planted_bisection_maximum_cut_instance(
    n: int,
    d: int = 3,
    eta: float = 0.4,
    wmin: float = 0.0,
    wmax: float = 1.0,
    seed: int | None = None,
) -> dict:
    """
    Generates a random planted bisection max cut instance.

    Parameters
    ----------
    n : int
        Size of the instance, which is the number of nodes of G.
    d : int, optional
        Degree of each node, by default 3
    eta : float, optional
        Fraction of edges between the two partitions, by default 0.4
    wmin : float, optional
        Minimum weight of the edges, by default 0.0
    wmax : float, optional
        Maximum weight of the edges, by default 1.0
    seed : int | None, optional
        Per-instance seed for append-stable reproducibility. If None, the global
        NumPy RNG state is used.

    Returns
    -------
    dict
        The parameter dictionary of the instance.
    """
    W, _ = planted_bisection_pos_adj(
        n=n, d=d, eta=eta, wmin=wmin, wmax=wmax, seed=seed, forbid_bipartite=True
    )
    model_parameters = {MaximumCutParameter.WEIGHTEDADJACENCYMATRIX.value: W}
    return model_parameters


def generate_random_lexico_blowup_maximum_cut_instance(
    n_base: int,
    d: int = 3,
    t: int = 4,
    wmin: float = 0.0,
    wmax: float = 1.0,
    seed: int | None = None,
    minimize_triangles: bool = True,
) -> dict:
    """
    Generates a random lexico blowup max cut instance.

    Parameters
    ----------
    n_base : int
        Base size of the instance.
    d : int, optional
        Degree of each node, by default 3
    t : int, optional
        Blowup factor, by default 4
    wmin : float, optional
        Minimum weight of the edges, by default 0.0
    wmax : float, optional
        Maximum weight of the edges, by default 1.0
    seed : int | None, optional
        Per-instance seed for append-stable reproducibility. If None, the global
        NumPy RNG state is used.
    minimize_triangles : bool, optional
        Whether to minimize triangles, by default True

    Returns
    -------
    dict
        The parameter dictionary of the instance.
    """
    W, _ = lexico_blowup_pos_adj(
        n_base=n_base,
        d=d,
        t=t,
        wmin=wmin,
        wmax=wmax,
        seed=seed,
        minimize_triangles=minimize_triangles,
        forbid_bipartite=True,
    )
    model_parameters = {MaximumCutParameter.WEIGHTEDADJACENCYMATRIX.value: W}
    return model_parameters


def generate_random_chimera_maximum_cut_instance(
    L: int = 3, wmin: float = 0.0, wmax: float = 1.0, seed: int | None = None
) -> dict:
    """
    Generates a random chimera max cut instance.

    Parameters
    ----------
    L : int, optional
        Chimera lattice size, by default 3
    wmin : float, optional
        Minimum weight of the edges, by default 0.0
    wmax : float, optional
        Maximum weight of the edges, by default 1.0
    seed : int | None, optional
        Per-instance seed for append-stable reproducibility. If None, the global
        NumPy RNG state is used.

    Returns
    -------
    dict
        The parameter dictionary of the instance.
    """
    W, _ = chimera_pos_broken_bipartite(L=L, wmin=wmin, wmax=wmax, seed=seed)
    model_parameters = {MaximumCutParameter.WEIGHTEDADJACENCYMATRIX.value: W}
    return model_parameters


def generate_random_independent_set_instance(n: int, z: float = 0.3) -> dict:
    """
    Generates a random independent set instance.

    Parameters
    ----------
    n : int
        Size of the instance, which is the number of nodes of G.
    z : float, optional
        Average Percentage of zeroes in the adjacency matrix of G, by default 0.2

    Returns
    -------
    dict
        The parameter dictionary of the instance.
    """
    assert 0 <= z <= 1, "Zero Parameter z must lie in [0, 1]"
    adjacency_matrix = np.ones(shape=(n, n), dtype=int)
    for i in range(n):
        adjacency_matrix[i, i] = 0
    for i in range(n):
        for j in range(i, n):
            if np.random.rand() < z:
                adjacency_matrix[i, j] = 0
                adjacency_matrix[j, i] = 0

    model_parameters = {
        MaximumIndependentSetParameter.ADJACENCYMATRIX.value: adjacency_matrix,
        MaximumIndependentSetParameter.NODEWEIGHTS.value: [1 for _ in range(n)],
    }
    return model_parameters


def generate_random_weighted_independent_set_instance(n: int, z: float = 0.3) -> dict:
    """
    Generates a random independent set instance.

    Parameters
    ----------
    n : int
        Size of the instance, which is the number of nodes of G.
    z : float, optional
        Average Percentage of zeroes in the adjacency matrix of G, by default 0.2

    Returns
    -------
    dict
        The parameter dictionary of the instance.
    """
    assert 0 <= z <= 1, "Zero Parameter z must lie in [0, 1]"
    adjacency_matrix = np.ones(shape=(n, n), dtype=int)
    for i in range(n):
        adjacency_matrix[i, i] = 0
    for i in range(n):
        for j in range(i, n):
            if np.random.rand() < z:
                adjacency_matrix[i, j] = 0
                adjacency_matrix[j, i] = 0

    model_parameters = {
        MaximumIndependentSetParameter.ADJACENCYMATRIX.value: adjacency_matrix,
        MaximumIndependentSetParameter.NODEWEIGHTS.value: [
            np.random.randint(1, 10) for _ in range(n)
        ],
    }
    return model_parameters


def generate_random_vehicle_routing_instance(
    n: int, m: int = -1, k: int = -1, seed: int | None = None
) -> dict:
    """
    Generates a random euclidean vehicle routing instance with nodes in the [0, 1] x [0, 1] square.

    Parameters
    ----------
    n : int
        Number of nodes.
    m : int, optional
        Number of vehicles, by default randomly generated., by default -1
    k : int, optional
        Vehicle Capacity, by default randomly generated., by default -1
    seed : int | None, optional
        Per-instance seed for append-stable reproducibility. If None, the global
        Python and NumPy RNG states are used.

    Returns
    -------
    dict
        The parameter dictionary of the instance.
    """

    np_rng = np.random.default_rng(seed) if seed is not None else None
    py_rng = random.Random(seed) if seed is not None else None

    points = np_rng.random((n, 2)) if np_rng is not None else np.random.rand(n, 2)
    distance_matrix = np.zeros((n, n))
    if m == -1:
        m = py_rng.randint(1, n - 1) if py_rng is not None else random.randint(1, n - 1)
    if k == -1:
        if m == 1:
            k = n
        else:
            k = (
                py_rng.randint(math.ceil(n / m) + 1, n - 1)
                if py_rng is not None
                else random.randint(math.ceil(n / m) + 1, n - 1)
            )

    for i in range(n):
        for j in range(i + 1, n):
            distance_matrix[i, j] = np.linalg.norm(points[i] - points[j])
            distance_matrix[j, i] = distance_matrix[i, j]

    model_parameters = {
        VehicleRoutingParameter.DISTANCEMATRIX.value: distance_matrix,
        VehicleRoutingParameter.NUMVEHICLES.value: m,
        VehicleRoutingParameter.VEHICLECAPACITY.value: k,
    }
    return model_parameters


def generate_random_container_scheduling_instance(num_containers, T, num_bays):

    def erzeuge_beispiel_modell(_num_containers, _T, _num_bays):
        base_data = [[0 for _ in range(_T)] for _ in range(_num_bays)]
        for c in range(_num_containers):
            slot = random.randint(0, (_T - 1))
            bay = random.randint(0, (_num_bays - 1))
            while base_data[bay][slot] != 0:
                slot = random.randint(0, (_T - 1))
                bay = random.randint(0, (_num_bays - 1))
            base_data[bay][slot] = c + 1
        for b in range(_num_bays):
            for s in range(_T):
                if base_data[b][s] != 0:
                    vorher = random.randint(1, 6)
                    danach = random.randint(1, 6)

                    for v in range(vorher):

                        if (s - v) >= 0:
                            if (base_data[b][s - v] == 0) and (
                                (base_data[b][s - v + 1]) * v == base_data[b][s]
                            ):
                                base_data[b][s - v] = base_data[b][s]

                    for d in range(danach):

                        if (s + d) <= (_T - 1):
                            if (base_data[b][s + d] == 0) and (
                                base_data[b][s + d - 1] == base_data[b][s]
                            ):
                                base_data[b][s + d] = base_data[b][s]

        return base_data

    def beispieldaten(base_data, _num_containers):
        liste = [0 for i in range(_num_containers)]
        c = 0
        anzahl_slots = len(base_data[0])
        anzahl_bays = len(base_data)
        for b in range(anzahl_bays):
            for s in range(anzahl_slots):
                if (base_data[b][s] != 0) and (c != base_data[b][s]):
                    c = base_data[b][s]
                    earliest = s - random.randint(0, s)
                    i = 1
                    try:
                        while base_data[b][s + i] == c:
                            i += 1
                    except IndexError:
                        i = i
                    ausladedauer = i
                    if (ausladedauer + s) == anzahl_slots:
                        latest = anzahl_slots - 1
                    else:
                        latest = (
                            s
                            + ausladedauer
                            + random.randint(0, (anzahl_slots - (ausladedauer + s + 1)))
                        )
                    liste[c - 1] = (earliest, latest, ausladedauer)

        return liste  # ((earliest, latest, ausladedauer), ...)

    def beispieldaten_eingeschraenkte_bays(beispielmodell, _num_containers):

        liste = [0 for _ in range(_num_containers)]
        c = 0
        anzahl_slots = len(beispielmodell[0])
        anzahl_bays = len(beispielmodell)
        for b in range(anzahl_bays):
            for s in range(anzahl_slots):
                if (beispielmodell[b][s] != 0) and (c != beispielmodell[b][s]):
                    c = beispielmodell[b][s]
                    earliest = s - random.randint(0, s)
                    i = 1
                    try:
                        while beispielmodell[b][s + i] == c:
                            i += 1
                    except IndexError:
                        i = i
                    ausladedauer = i
                    if (ausladedauer + s) == anzahl_slots:
                        latest = anzahl_slots - 1
                    else:
                        latest = (
                            s
                            + ausladedauer
                            + random.randint(0, (anzahl_slots - (ausladedauer + s + 1)))
                        )

                    erlaubte_bays = [0 for i in range(anzahl_bays)]
                    erlaubte_bays[b] = 1

                    anzahl_erlaubte_bays_zusaetzlich = random.randint(
                        0, anzahl_bays - 1
                    )
                    for i in range(anzahl_erlaubte_bays_zusaetzlich):
                        bay = random.randint(0, anzahl_bays - 1)
                        erlaubte_bays[bay] = 1

                    liste[c - 1] = [earliest, latest, ausladedauer, erlaubte_bays, []]
        return liste

    def verknuepfte_container(beispiel_modell, verknuepfte_bays, anzahl_container):
        verknuepfte_container = []
        container = [1 for i in range(anzahl_container)]
        for b in range(len(beispiel_modell)):
            for s in range(len(beispiel_modell)):
                # verknuepfung_erzeugen = random.randint(0, 1)
                # if verknuepfung_erzeugen == 1:
                c = beispiel_modell[b][s]
                if container[c - 1] == 1 and (c != 0):
                    i = 0
                    while (
                        (beispiel_modell[b][i] == 0) or (beispiel_modell[b][i] == c)
                    ) and ((i + s + 1) < len(beispiel_modell[0])):
                        i += 1

                    if (i != 0) and (c != beispiel_modell[b][i]):
                        if beispiel_modell[b][i] == 0:
                            entry = num_containers - 1
                        else:
                            entry = beispiel_modell[b][i] - 1
                        verknuepfte_container.append([c - 1, entry])
                        container[c - 1] = 0
                        container[beispiel_modell[b][i] - 1] = 0

        return verknuepfte_container

    bsp_model = erzeuge_beispiel_modell(num_containers, T, num_bays)
    container_data = beispieldaten_eingeschraenkte_bays(bsp_model, num_containers)
    container_groups = verknuepfte_container(bsp_model, [], num_containers)
    for group in container_groups:
        for entry in group:
            container_data[entry][4] = group
    model_parameters = {
        ContainerSchedulingParameter.CONTAINERDATA.value: container_data,
        ContainerSchedulingParameter.T.value: T,
        ContainerSchedulingParameter.NUMBAYS.value: num_bays,
        ContainerSchedulingParameter.BAYGROUPS.value: [],
    }
    return model_parameters


def generate_random_portfolio_optimization_instance(
    num_brands: int, num_facings_per_brand: int
):
    """
    Generate a random portfolio optimization instance

    Parameters
    ----------
    num_brands : int
        The number of product brands.
    num_facings_per_brand : int
        The number of facings.
    """
    weights_values = {}
    budget = 0
    verbund = []
    for i in range(num_brands):
        for j in range(i + 1, num_brands):
            if np.random.rand() < 0.1:
                verbund.append([i, j])
    leistungsabschlag = {}

    for i in range(num_brands):
        lower = np.random.randint(2, 10)
        upper = np.random.randint(lower, 200)
        cost = np.random.randint(lower, upper + 1)
        win = np.random.randint(1, cost)
        weights_values.update({i: {}})
        for j in range(num_facings_per_brand):

            weights_values[i].update({j: [(j + 1) * cost, (j + 1) * win]})

    for i in range(num_brands):
        for j in range(i + 1, num_brands):
            if np.random.rand() < 0.1:
                leistungsabschlag.update({(i, j): 0.5 * np.random.rand()})

    max_budget = sum(
        weights_values[i][num_facings_per_brand - 1][0] for i in range(num_brands)
    )
    budget = np.random.randint(int(0.25 * max_budget), int(0.75 * max_budget))

    model_parameters = {
        PortfolioOptimizationParameter.WEIGHTSVALUES.value: weights_values,
        PortfolioOptimizationParameter.BUDGET.value: budget,
        PortfolioOptimizationParameter.VERBUND.value: verbund,
        PortfolioOptimizationParameter.LEISTUNGSABSCHLAG.value: leistungsabschlag,
    }
    return model_parameters


def generate_random_general_qubo_instance():
    pass


def generate_hhla_general_qubo_instance(i):
    path = "qubo_library/data/hhla_matrices"

    with open(f"{path}/tmp{i}.coo", "r") as file:
        qubo = file.read()

    model_parameters = {GeneralQUBOParameter.QUBOMATRIX.value: qubo}
    return model_parameters


def generate_random_dummy_instance(_):
    dummy_parameter_0 = np.random.randint(0, 100)
    dummy_parameter_1 = np.random.randint(0, 11)
    model_parameters = {
        DummyParameter.DUMMYPARAMETER0.value: dummy_parameter_0,
        DummyParameter.DUMMYPARAMETER1.value: dummy_parameter_1,
    }
    return model_parameters
