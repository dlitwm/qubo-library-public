import ast
import os
import re

from matplotlib import pyplot as plt
from matplotlib.ticker import EngFormatter, ScalarFormatter
from qubo_library.benchmark.metric import (
    get_gurobi_log_array,
    get_gurobi_time_for_value,
)
from qubo_library.enums.modelnames import QUBOModelName
from qubo_library.enums.problemnames import ProblemName
from qubo_library.enums.solvertypes import SolverType
from qubo_library.interface.library_import import (
    get_gurobi_log_filename,
    read_library_return_solutions,
)

DEFAULT_SERIES_COLORS = [
    "#E69F00",
    "#009E73",
    "#0072B2",
    "#CC79A7",
    "#D55E00",
    "#56B4E9",
]

DEFAULT_SERIES_MARKERS = ["o", "s", "^", "D", "v", "P", "X"]


def _normalize_instance_sort_value(value):
    if isinstance(value, (int, float)):
        return (0, value)
    if isinstance(value, str):
        return (1, value)
    if isinstance(value, (tuple, list)):
        return (2, tuple(_normalize_instance_sort_value(item) for item in value))
    return (3, str(value))


def _instance_sort_key(instance_key):
    try:
        parsed_key = ast.literal_eval(instance_key)
    except (ValueError, SyntaxError):
        return (1, str(instance_key))

    return (0, _normalize_instance_sort_value(parsed_key))


def _sorted_instance_keys(library: dict):
    return sorted(library.keys(), key=_instance_sort_key)


def _apply_instance_axis(ax, instance_ids, slot_borders, kwargs, text_sizes, layout):
    group_by = kwargs.get("instance_group_by")
    max_ticks = kwargs.get("max_x_ticks")
    if max_ticks is not None and (
        isinstance(max_ticks, bool) or not isinstance(max_ticks, int) or max_ticks < 1
    ):
        raise ValueError("max_x_ticks must be a positive integer.")
    if group_by is not None and not callable(group_by):
        raise ValueError("instance_group_by must be callable.")

    if group_by is None:
        ticks = [
            (slot_borders[i] + slot_borders[i + 1]) / 2
            for i in range(len(instance_ids))
        ]
        labels = list(instance_ids)
        borders = slot_borders[1:-1]
        rotation = "vertical"
    else:
        groups = [group_by(key) for key in instance_ids]
        starts = [0] + [i for i in range(1, len(groups)) if groups[i] != groups[i - 1]]
        ends = starts[1:] + [len(groups)]
        ticks = [
            (slot_borders[start] + slot_borders[end]) / 2
            for start, end in zip(starts, ends)
        ]
        labels = [str(groups[start]) for start in starts]
        borders = [slot_borders[start] for start in starts[1:]]
        rotation = "horizontal"

    if max_ticks is not None and len(ticks) > max_ticks:
        indices = [i * len(ticks) // max_ticks for i in range(max_ticks)]
        ticks = [ticks[i] for i in indices]
        labels = [labels[i] for i in indices]

    ax.set_xticks(ticks)
    ax.set_xticklabels(
        labels, rotation=rotation, fontsize=text_sizes["x_tick_font_size"]
    )
    for border in borders:
        ax.axvline(x=border, color="silver", lw=layout["separator_line_width"])


def _resolve_style_map(series_keys, explicit_map, explicit_list, default_values):
    if explicit_map is not None:
        return {
            key: explicit_map.get(key, default_values[index % len(default_values)])
            for index, key in enumerate(series_keys)
        }

    if explicit_list:
        return {
            key: explicit_list[index % len(explicit_list)]
            for index, key in enumerate(series_keys)
        }

    return {
        key: default_values[index % len(default_values)]
        for index, key in enumerate(series_keys)
    }


def _resolve_plot_styles(series_keys, kwargs):
    colormap = _resolve_style_map(
        series_keys,
        kwargs.get("colormap"),
        kwargs.get("color_list"),
        DEFAULT_SERIES_COLORS,
    )
    marker_map = _resolve_style_map(
        series_keys,
        kwargs.get("marker_map", kwargs.get("symbol_map")),
        kwargs.get("marker_list", kwargs.get("symbol_list")),
        DEFAULT_SERIES_MARKERS,
    )
    return colormap, marker_map


def _plot_solver_series(
    ax,
    x_values,
    y_values,
    *,
    color,
    marker,
    s,
    alpha,
    connect_points,
    line_style,
    line_width,
    marker_size,
):
    if not x_values:
        return None

    if connect_points:
        (line,) = ax.plot(
            x_values,
            y_values,
            color=color,
            marker=marker,
            linestyle=line_style,
            linewidth=line_width,
            markersize=marker_size,
            alpha=alpha,
            markeredgecolor="white",
            markeredgewidth=0.6,
        )
        return line

    return ax.scatter(
        x_values,
        y_values,
        c=color,
        s=marker_size**2,
        alpha=alpha,
        marker=marker,
        edgecolors="white",
        linewidths=0.6,
    )


def _build_instance_ranges(instance_to_values: dict, instance_to_x: dict):
    indices = sorted(instance_to_values.keys())
    xs = []
    y_mins = []
    y_maxs = []
    y_centers = []

    for idx in indices:
        values = [value for value in instance_to_values[idx] if value is not None]
        if not values:
            continue
        xs.append(instance_to_x[idx])
        y_mins.append(min(values))
        y_maxs.append(max(values))
        y_centers.append(sum(values) / len(values))

    return xs, y_mins, y_maxs, y_centers


def _compute_instance_metric_ranges(values_by_instance: dict[int, list[float]]):
    return {
        instance_index: (min(values), max(values))
        for instance_index, values in values_by_instance.items()
        if values
    }


def _normalize_instance_metric(value: float, value_range: tuple[float, float] | None):
    if value_range is None:
        return value
    minimum, maximum = value_range
    if minimum == maximum:
        return 0.5
    return (value - minimum) / (maximum - minimum)


def _normalize_instance_plot_data(
    pairs_per_solver,
    pair_instance_values,
    pairs_infeasible,
    bounds_by_pair,
):
    values_by_instance = {}
    for points in pairs_per_solver:
        for instance_index, _, value in points:
            values_by_instance.setdefault(instance_index, []).append(value)
    for instance_index, _, value in pairs_infeasible:
        values_by_instance.setdefault(instance_index, []).append(value)
    for bounds in bounds_by_pair.values():
        for instance_index, value in bounds.items():
            values_by_instance.setdefault(instance_index, []).append(value)

    ranges = _compute_instance_metric_ranges(values_by_instance)
    normalized_pairs = [
        [
            (
                instance_index,
                x_value,
                _normalize_instance_metric(value, ranges.get(instance_index)),
            )
            for instance_index, x_value, value in points
        ]
        for points in pairs_per_solver
    ]
    normalized_instance_values = [
        {
            instance_index: [
                _normalize_instance_metric(value, ranges.get(instance_index))
                for value in values
            ]
            for instance_index, values in instance_values.items()
        }
        for instance_values in pair_instance_values
    ]
    normalized_infeasible = [
        (
            instance_index,
            x_value,
            _normalize_instance_metric(value, ranges.get(instance_index)),
        )
        for instance_index, x_value, value in pairs_infeasible
    ]
    normalized_bounds = {
        pair: {
            instance_index: _normalize_instance_metric(
                value, ranges.get(instance_index)
            )
            for instance_index, value in bounds.items()
        }
        for pair, bounds in bounds_by_pair.items()
    }
    return (
        normalized_pairs,
        normalized_instance_values,
        normalized_infeasible,
        normalized_bounds,
    )


def _relative_to_best_plot_data(
    pairs_per_solver,
    pair_instance_values,
    pairs_infeasible,
    bounds_by_pair,
):
    best_by_instance = {}
    for points in pairs_per_solver:
        for instance_index, _, value in points:
            if instance_index not in best_by_instance:
                best_by_instance[instance_index] = value
            else:
                best_by_instance[instance_index] = max(
                    best_by_instance[instance_index], value
                )

    def relative(instance_index, value):
        if instance_index not in best_by_instance:
            raise ValueError(
                f"No feasible reference value for instance {instance_index}."
            )
        best = best_by_instance[instance_index]
        if best <= 0:
            raise ValueError(
                f"Best value for instance {instance_index} must be positive."
            )
        return 100 * value / best

    return (
        [
            [(i, x, relative(i, value)) for i, x, value in points]
            for points in pairs_per_solver
        ],
        [
            {
                i: [relative(i, value) for value in values]
                for i, values in series.items()
            }
            for series in pair_instance_values
        ],
        [(i, x, relative(i, value)) for i, x, value in pairs_infeasible],
        {
            pair: {i: relative(i, value) for i, value in bounds.items()}
            for pair, bounds in bounds_by_pair.items()
        },
    )


def _plot_solver_series_with_range_band(
    ax,
    x_values,
    y_values,
    *,
    instance_to_values,
    instance_to_x,
    color,
    marker,
    s,
    alpha,
    connect_points,
    line_style,
    line_width,
    marker_size,
    use_range_band,
    range_band_alpha,
    range_line_width,
    show_repeat_points_with_band,
):
    has_multiple_per_instance = any(
        len(values) > 1 for values in instance_to_values.values()
    )

    if connect_points and use_range_band and has_multiple_per_instance:
        xs, y_mins, y_maxs, y_centers = _build_instance_ranges(
            instance_to_values, instance_to_x
        )
        if xs:
            ax.fill_between(
                xs, y_mins, y_maxs, color=color, alpha=range_band_alpha, linewidth=0.0
            )
            ax.plot(
                xs,
                y_mins,
                color=color,
                linestyle=line_style,
                linewidth=range_line_width,
                alpha=min(1.0, alpha * 0.85),
            )
            ax.plot(
                xs,
                y_maxs,
                color=color,
                linestyle=line_style,
                linewidth=range_line_width,
                alpha=min(1.0, alpha * 0.85),
            )
            (handle,) = ax.plot(
                xs,
                y_centers,
                color=color,
                marker=marker,
                linestyle=line_style,
                linewidth=line_width,
                markersize=marker_size,
                alpha=alpha,
                markeredgecolor="white",
                markeredgewidth=0.6,
            )
            if show_repeat_points_with_band and x_values:
                ax.scatter(
                    x_values,
                    y_values,
                    c=color,
                    s=max(4.0, (marker_size * 0.55) ** 2),
                    alpha=min(0.45, alpha),
                    marker=marker,
                    linewidths=0,
                )
            return handle

    return _plot_solver_series(
        ax,
        x_values,
        y_values,
        color=color,
        marker=marker,
        s=s,
        alpha=alpha,
        connect_points=connect_points,
        line_style=line_style,
        line_width=line_width,
        marker_size=marker_size,
    )


def _display_labels(solver_model_combinations, label_map: dict | None):
    if label_map is None:
        return list(solver_model_combinations)
    return [label_map.get(pair, pair) for pair in solver_model_combinations]


def _display_bound_labels(solver_model_combinations, label_map: dict | None):
    return [
        f"{label} Bound"
        for label in _display_labels(solver_model_combinations, label_map)
    ]


def _resolve_plot_layout(kwargs, default_symbol_size: float):
    symbol_size = kwargs.get(
        "symbol_size", kwargs.get("marker_size", default_symbol_size)
    )
    separator_line_width = kwargs.get(
        "separator_line_width", kwargs.get("vertical_line_width", 0.3)
    )
    show_horizontal_grid = kwargs.get(
        "show_horizontal_grid", kwargs.get("show_grid", True)
    )
    grid_line_width = kwargs.get("grid_line_width", 0.6)
    grid_alpha = kwargs.get("grid_alpha", 0.8)
    return {
        "symbol_size": symbol_size,
        "separator_line_width": separator_line_width,
        "show_horizontal_grid": show_horizontal_grid,
        "grid_line_width": grid_line_width,
        "grid_alpha": grid_alpha,
    }


def _resolve_text_sizes(
    kwargs, *, default_title_size: float, default_legend_size: float
):
    title_font_size = kwargs.get(
        "title_font_size", kwargs.get("title_size", default_title_size)
    )
    legend_font_size = kwargs.get(
        "legend_font_size", kwargs.get("legend_size", default_legend_size)
    )
    x_tick_font_size = kwargs.get("x_tick_font_size", kwargs.get("xtick_font_size", 8))
    y_tick_font_size = kwargs.get(
        "y_tick_font_size", kwargs.get("ytick_font_size", x_tick_font_size)
    )
    axis_label_font_size = kwargs.get(
        "axis_label_font_size", kwargs.get("label_font_size", 10)
    )
    x_label_font_size = kwargs.get(
        "x_label_font_size",
        kwargs.get(
            "xlabel_font_size",
            kwargs.get("x_axis_label_font_size", axis_label_font_size),
        ),
    )
    y_label_font_size = kwargs.get(
        "y_label_font_size",
        kwargs.get(
            "ylabel_font_size",
            kwargs.get("y_axis_label_font_size", axis_label_font_size),
        ),
    )
    return {
        "title_font_size": title_font_size,
        "legend_font_size": legend_font_size,
        "x_tick_font_size": x_tick_font_size,
        "y_tick_font_size": y_tick_font_size,
        "axis_label_font_size": axis_label_font_size,
        "x_label_font_size": x_label_font_size,
        "y_label_font_size": y_label_font_size,
    }


def _apply_y_scale(ax, kwargs):
    y_scale = str(kwargs.get("y_scale", kwargs.get("yscale", "linear"))).strip().lower()
    if y_scale == "log":
        ax.set_yscale("log", nonpositive="clip")
    elif y_scale == "symlog":
        linthresh = kwargs.get(
            "y_symlog_linthresh", kwargs.get("symlog_linthresh", 1.0)
        )
        ax.set_yscale("symlog", linthresh=linthresh)
    else:
        ax.set_yscale("linear")


def _apply_y_tick_format(ax, kwargs):
    if ax.get_yscale() != "linear":
        return

    compact_y_ticks = bool(kwargs.get("compact_y_ticks", False))
    y_tick_format = (
        str(kwargs.get("y_tick_format", kwargs.get("y_axis_number_format", "plain")))
        .strip()
        .lower()
    )

    if compact_y_ticks and y_tick_format == "plain":
        y_tick_format = "scientific"

    if y_tick_format in {"sci", "scientific"}:
        power = kwargs.get("y_scientific_power", kwargs.get("y_sci_power"))
        formatter = ScalarFormatter(useMathText=True)
        formatter.set_scientific(True)
        if power is None:
            formatter.set_powerlimits((0, 0))
            ax.ticklabel_format(
                axis="y", style="sci", scilimits=(0, 0), useMathText=True
            )
        else:
            power = int(power)
            formatter.set_powerlimits((power, power))
            ax.ticklabel_format(
                axis="y", style="sci", scilimits=(power, power), useMathText=True
            )
        ax.yaxis.set_major_formatter(formatter)
        return

    if y_tick_format in {"eng", "engineering"}:
        unit = str(kwargs.get("y_eng_unit", ""))
        sep = str(kwargs.get("y_eng_sep", ""))
        ax.yaxis.set_major_formatter(EngFormatter(unit=unit, sep=sep))
        return

    formatter = ScalarFormatter(useMathText=False)
    formatter.set_scientific(False)
    ax.yaxis.set_major_formatter(formatter)


def _resolve_legend_config(kwargs):
    legend_position = kwargs.get(
        "legend_position", kwargs.get("legend_location", "beside")
    )
    normalized_position = str(legend_position).strip().lower().replace(" ", "_")

    if normalized_position == "upper_left":
        return {
            "loc": "upper left",
            "bbox_to_anchor": None,
            "borderaxespad": 0.4,
            "tight_layout_rect": (0, 0, 1, 1),
        }
    if normalized_position == "upper_right":
        return {
            "loc": "upper right",
            "bbox_to_anchor": None,
            "borderaxespad": 0.4,
            "tight_layout_rect": (0, 0, 1, 1),
        }
    if normalized_position == "lower_left":
        return {
            "loc": "lower left",
            "bbox_to_anchor": None,
            "borderaxespad": 0.4,
            "tight_layout_rect": (0, 0, 1, 1),
        }

    return {
        "loc": "upper left",
        "bbox_to_anchor": (1.01, 1.0),
        "borderaxespad": 0.0,
        "tight_layout_rect": (0, 0, 0.82, 1),
    }


def _apply_legend(ax, handles, labels, fontsize, kwargs):
    legend_config = _resolve_legend_config(kwargs)
    legend_kwargs = {
        "ncol": 1,
        "loc": legend_config["loc"],
        "borderaxespad": legend_config["borderaxespad"],
        "fontsize": fontsize,
    }
    if legend_config["bbox_to_anchor"] is not None:
        legend_kwargs["bbox_to_anchor"] = legend_config["bbox_to_anchor"]

    ax.legend(tuple(handles), tuple(labels), **legend_kwargs)
    return legend_config


def _resolve_metric_key(solver_entry: dict, requested_metric: str) -> str:
    if isinstance(requested_metric, str) and requested_metric.startswith("@"):
        return requested_metric
    if requested_metric == "values" and "problem_values" in solver_entry:
        return "problem_values"
    return requested_metric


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


def _token_variants(value) -> set[str]:
    text = str(value).strip()
    lowered = text.lower()
    variants = {lowered}
    if "." in lowered:
        variants.add(lowered.split(".")[-1])
    return variants


def _resolve_bound_pairs(
    solver_model_combinations, solver_model_combinations_dict, bounds_request
):
    if bounds_request in (None, False):
        return []

    if bounds_request is True:
        return [
            pair
            for pair in solver_model_combinations
            if solver_model_combinations_dict[pair]["solver_name"]
            in {"GurobiSolver", "GurobiQUBOSolver"}
        ]

    if isinstance(bounds_request, (str, int, float)):
        bounds_request = [bounds_request]

    requested_tokens = set()
    for item in bounds_request:
        requested_tokens |= _token_variants(item)

    selected_pairs = []
    for pair in solver_model_combinations:
        solver_name = solver_model_combinations_dict[pair]["solver_name"]
        if solver_name not in {"GurobiSolver", "GurobiQUBOSolver"}:
            continue

        pair_solver_title, pair_model_name = ast.literal_eval(pair)
        candidate_tokens = set()
        candidate_tokens |= _token_variants(pair)
        candidate_tokens |= _token_variants(pair_solver_title)
        candidate_tokens |= _token_variants(solver_name)
        candidate_tokens |= _token_variants(pair_model_name)
        candidate_tokens |= _token_variants(
            solver_model_combinations_dict[pair].get("model_name", pair_model_name)
        )

        if requested_tokens & candidate_tokens:
            selected_pairs.append(pair)

    return selected_pairs


def _extract_best_bound_from_log(solutions_path: str, log_file_name: str):
    log_path = os.path.join(solutions_path, log_file_name)
    best_bound_pattern = re.compile(
        r"best bound\s+([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
    )
    try:
        with open(log_path, "r", encoding="utf-8", errors="ignore") as log_file:
            lines = log_file.readlines()
    except OSError:
        return None

    for line in reversed(lines):
        match = best_bound_pattern.search(line)
        if match:
            return float(match.group(1))

    try:
        log_array = get_gurobi_log_array(solutions_path, log_file_name)
    except OSError:
        log_array = []

    for row in reversed(log_array[1:] if len(log_array) > 1 else []):
        if len(row) < 2:
            continue
        bound = _coerce_float(row[1])
        if bound is not None:
            return bound

    return None


def _normalize_bound_to_metric(
    problem_name: ProblemName, model_name: str, bound_value: float
) -> float:
    if (
        problem_name == ProblemName.MAXIMUMCUTPROBLEM
        and model_name == QUBOModelName.MAXIMUMCUTQUBO.value
    ):
        return -bound_value
    return bound_value


def _collect_gurobi_bounds(
    library: dict,
    instance_ids: list,
    solver_model_combinations_dict: dict,
    selected_bound_pairs: list,
    problem_name: ProblemName,
    library_number: int,
    negator: dict,
):
    if not selected_bound_pairs:
        return {}

    solutions_path = f"qubo_library/data/usecases/{problem_name.value}/Solutions/Library_{library_number}/"
    pair_to_instance_bounds = {pair: {} for pair in selected_bound_pairs}

    for instance_index, instance_id in enumerate(instance_ids):
        problem_id = library[instance_id].get("problem_id")
        for pair in selected_bound_pairs:
            if pair not in library[instance_id]:
                continue
            model_name = solver_model_combinations_dict[pair]["model_name"]
            model_instance_id = library[instance_id][pair].get("model_instance_id")
            log_file_name = get_gurobi_log_filename(
                problem_name,
                library_number,
                problem_id,
                model_instance_id,
            )
            if log_file_name is None:
                continue

            bound_value = _extract_best_bound_from_log(solutions_path, log_file_name)
            if bound_value is None:
                continue

            metric_bound = _normalize_bound_to_metric(
                problem_name, model_name, bound_value
            )
            pair_to_instance_bounds[pair][instance_index] = (
                negator.get(pair, 1) * metric_bound
            )

    return pair_to_instance_bounds


def _draw_instance_bound_lines(
    ax,
    pair_to_instance_bounds: dict,
    colormap: dict,
    slot_borders: list,
    *,
    line_style: str,
    line_width: float,
    alpha: float,
):
    if not pair_to_instance_bounds:
        return [], []

    handles = []
    displayed_pairs = []
    for pair, bounds_by_instance in pair_to_instance_bounds.items():
        handle = None
        for instance_index, bound_value in bounds_by_instance.items():
            if instance_index + 1 >= len(slot_borders):
                continue
            handle = ax.hlines(
                y=bound_value,
                xmin=slot_borders[instance_index],
                xmax=slot_borders[instance_index + 1],
                colors=colormap[pair],
                linestyles=line_style,
                linewidth=line_width,
                alpha=alpha,
            )
        if handle is not None:
            handles.append(handle)
            displayed_pairs.append(pair)

    return handles, displayed_pairs


def _reaches_target(value: float, target_value: float, sense: str) -> bool:
    tolerance = 1e-9 * max(1.0, abs(value), abs(target_value))
    if sense == "min":
        return value <= target_value + tolerance
    return value + tolerance >= target_value


def _fallback_at_times(
    entry: dict, target_value: float, sense: str, run_indices: list
) -> dict:
    problem_values = entry.get("problem_values", {})
    runtimes = entry.get("runtimes", {})
    fallback_times = {}

    for index in run_indices:
        value = problem_values.get(index)
        runtime = runtimes.get(index)
        reached_target = False

        if value is not None:
            reached_target = _reaches_target(value, target_value, sense)

        fallback_times[index] = (
            runtime if reached_target and runtime is not None else -1
        )

    return fallback_times


def _inject_gurobi_at_metrics(
    library: dict,
    problem_name: ProblemName,
    library_number: int,
    y: dict,
    model_names_by_pair: dict | None = None,
) -> None:
    for pair, requested_metric in y.items():
        if not isinstance(requested_metric, str) or not requested_metric.startswith(
            "@"
        ):
            continue

        target_pair = requested_metric[1:]
        _, model_title = ast.literal_eval(pair)
        model_name = (model_names_by_pair or {}).get(pair, model_title)
        for instance_id in library:
            if (
                pair not in library[instance_id]
                or target_pair not in library[instance_id]
            ):
                continue

            target_problem_values = library[instance_id][target_pair].get(
                "problem_values", {}
            )
            target_values = [
                value for value in target_problem_values.values() if value is not None
            ]
            run_indices = list(library[instance_id][pair].get("values", {}).keys())
            if not run_indices:
                run_indices = [0]

            if not target_values:
                library[instance_id][pair][requested_metric] = {
                    index: -1 for index in run_indices
                }
                continue

            problem_target_value = min(target_values)
            problem_sense = "min"
            log_target_value = problem_target_value
            log_sense = "min"

            if problem_name == ProblemName.MAXIMUMCUTPROBLEM:
                problem_target_value = max(target_values)
                problem_sense = "max"
                if model_name == QUBOModelName.MAXIMUMCUTQUBO.value:
                    log_target_value = -problem_target_value
                else:
                    log_target_value = problem_target_value
                    log_sense = "max"

            fallback_times = _fallback_at_times(
                library[instance_id][pair],
                problem_target_value,
                problem_sense,
                run_indices,
            )

            model_instance_id = library[instance_id][pair].get("model_instance_id")
            log_file_name = get_gurobi_log_filename(
                problem_name,
                library_number,
                library[instance_id]["problem_id"],
                model_instance_id,
            )
            if log_file_name is None:
                library[instance_id][pair][requested_metric] = fallback_times
                continue

            log_array = get_gurobi_log_array(
                f"qubo_library/data/usecases/{problem_name.value}/Solutions/Library_{library_number}/",
                log_file_name,
            )
            gurobi_time = get_gurobi_time_for_value(
                log_array, log_target_value, sense=log_sense
            )
            if gurobi_time is None:
                library[instance_id][pair][requested_metric] = fallback_times
                continue

            library[instance_id][pair][requested_metric] = {
                index: gurobi_time for index in run_indices
            }


def _save_current_figure(
    solutions_path: str, filename: str, file_formats, dpi: int
) -> None:
    if isinstance(file_formats, str):
        file_formats = [file_formats]
    if file_formats is None:
        file_formats = []

    root, ext = os.path.splitext(filename)
    if ext and not file_formats:
        plt.savefig(f"{solutions_path}/{filename}", dpi=dpi)
        return

    if not file_formats:
        file_formats = ["png"]

    target_root = root if root else filename
    for file_format in file_formats:
        plt.savefig(
            f"{solutions_path}/{target_root}.{file_format}", dpi=dpi, format=file_format
        )


def visualize_library_results(problem_name: ProblemName, library_number: int, **kwargs):
    """Plot selected metrics; ``normalize=True`` scales values per instance to [0, 1].

    ``instance_group_by`` maps each instance key to a label for its contiguous
    group. ``max_x_ticks`` optionally limits displayed labels without filtering
    data. Without either option, every instance is labeled as before.
    ``relative_to_best=True`` expresses values as a percentage of the best
    feasible observed value per instance, which must be positive. Bounds and
    infeasible values do not determine the reference.
    """
    loaded_results = kwargs.get("loaded_results")
    if loaded_results is None:
        library, information = read_library_return_solutions(
            problem_name, library_number
        )
    else:
        library, information = loaded_results
    requested_instance_keys = kwargs.get("instance_keys")
    if requested_instance_keys is not None:
        missing_instance_keys = set(requested_instance_keys) - set(library)
        if missing_instance_keys:
            raise ValueError(
                f"Instance keys not found in library {library_number}: "
                f"{sorted(missing_instance_keys)}"
            )
        if not requested_instance_keys:
            raise ValueError("instance_keys must contain at least one key.")
        library = {key: library[key] for key in requested_instance_keys}
    instance_ids = _sorted_instance_keys(library)
    num_instances = len(instance_ids)
    ax = plt.gca()

    save_figure = kwargs.get("save_figure", True)
    show_figure = kwargs.get("show_figure", True)
    filename = kwargs.get("filename", "plot")
    file_formats = kwargs.get("file_formats", None)
    title = kwargs.get("title", f"{problem_name.value} | library {library_number}")
    label_map = kwargs.get("label_map", None)
    dimensions = kwargs.get("dimensions", (21, 9))
    dpi = kwargs.get("dpi", 800)
    s = kwargs.get("s", 28 if num_instances <= 20 else 12)
    alpha = kwargs.get("alpha", 0.9)
    negate = kwargs.get("negator", {})
    solver_model_combinations = information["solver_model_combinations"]
    solver_model_combinations_dict = {
        pair: {
            "solver_title": ast.literal_eval(pair)[0],
            "solver_name": information["solvers"][ast.literal_eval(pair)[0]],
            "model_name": information.get("model_names_by_pair", {}).get(
                pair, ast.literal_eval(pair)[1]
            ),
            "model_title": ast.literal_eval(pair)[1],
        }
        for pair in solver_model_combinations
    }
    y = kwargs.get("y", {pair: "values" for pair in solver_model_combinations})
    negator = {pair: 1 for pair in solver_model_combinations}
    for pair in negate:
        negator[pair] = negate[pair]

    _inject_gurobi_at_metrics(
        library,
        problem_name,
        library_number,
        y,
        information.get("model_names_by_pair"),
    )

    num_repeats = [1 for _ in range(len(solver_model_combinations))]
    for pair in solver_model_combinations:
        if solver_model_combinations_dict[pair]["solver_name"] in SolverType.MIP.value:
            num_repeats[solver_model_combinations.index(pair)] = 1
        elif pair in SolverType.QUBO.value:
            num_repeats[solver_model_combinations.index(pair)] = information[
                "num_reruns_qubo"
            ]
        elif pair in SolverType.CQM.value:
            num_repeats[solver_model_combinations.index(pair)] = 1
    width = 1
    num_pairs = len(solver_model_combinations)
    slot_width = width / num_instances
    slot_borders = [i * slot_width for i in range(num_instances + 1)]
    slot_width = width / num_instances
    solver_gap = slot_width / (num_pairs + 1)

    pairs_nosol = []
    pairs_infeasible = []

    colormap, marker_map = _resolve_plot_styles(solver_model_combinations, kwargs)
    connect_points = kwargs.get(
        "connect_points", kwargs.get("connect_with_lines", False)
    )
    line_style = kwargs.get("line_style", "-")
    line_width = kwargs.get("line_width", 1.2)
    bounds_request = kwargs.get("bounds", kwargs.get("bound_solvers"))
    selected_bound_pairs = _resolve_bound_pairs(
        solver_model_combinations, solver_model_combinations_dict, bounds_request
    )
    bounds_line_style = kwargs.get(
        "bounds_line_style", kwargs.get("bound_line_style", "-")
    )
    bounds_line_width = kwargs.get(
        "bounds_line_width", kwargs.get("bound_line_width", 2.0)
    )
    bounds_alpha = kwargs.get("bounds_alpha", kwargs.get("bound_alpha", 0.95))
    normalize = bool(kwargs.get("normalize", False))
    relative_to_best = bool(kwargs.get("relative_to_best", False))
    if normalize and relative_to_best:
        raise ValueError("normalize and relative_to_best cannot both be enabled.")
    use_range_band = kwargs.get("connect_range_band", kwargs.get("range_band", True))
    range_band_alpha = kwargs.get("range_band_alpha", kwargs.get("band_alpha", 0.5))
    range_line_width = kwargs.get(
        "range_line_width", kwargs.get("band_line_width", max(0.8, line_width * 0.85))
    )
    show_repeat_points_with_band = kwargs.get("show_repeat_points_with_band", False)
    layout = _resolve_plot_layout(kwargs, max(5.0, s**0.5))
    text_sizes = _resolve_text_sizes(
        kwargs, default_title_size=12, default_legend_size=10
    )
    marker_size = layout["symbol_size"]
    alert_symbol_area = (marker_size**2) + 4
    pairs_per_solver = [[] for _ in range(num_pairs)]
    pair_instance_values = [dict() for _ in range(num_pairs)]
    pair_instance_x_values = [dict() for _ in range(num_pairs)]
    for i in range(len(instance_ids)):
        for j in range(num_pairs):
            if (
                solver_model_combinations[j] in library[instance_ids[i]]
                and solver_model_combinations[j] in y
            ):
                num_solutions = len(
                    library[instance_ids[i]][solver_model_combinations[j]][
                        "has_solution"
                    ]
                )
                for k in range(num_solutions):
                    x_value = slot_borders[i] + (j + 1) * solver_gap
                    metric_key = _resolve_metric_key(
                        library[instance_ids[i]][solver_model_combinations[j]],
                        y[solver_model_combinations[j]],
                    )
                    metric_values = library[instance_ids[i]][
                        solver_model_combinations[j]
                    ].get(metric_key, {})
                    if metric_key.startswith("@") and metric_values.get(k) == -1:
                        continue
                    if library[instance_ids[i]][solver_model_combinations[j]][
                        "has_solution"
                    ][k] and (k not in metric_values or metric_values[k] is None):
                        continue
                    if (
                        not library[instance_ids[i]][solver_model_combinations[j]][
                            "has_solution"
                        ][k]
                        or library[instance_ids[i]][solver_model_combinations[j]][
                            "values"
                        ][k]
                        is None
                    ):
                        y_value = 0
                        pairs_nosol.append((x_value, y_value))
                    elif not library[instance_ids[i]][solver_model_combinations[j]][
                        "feasible"
                    ][k]:
                        y_value = (
                            negator[solver_model_combinations[j]] * metric_values[k]
                        )
                        pairs_infeasible.append((i, x_value, y_value))
                    else:
                        y_value = (
                            negator[solver_model_combinations[j]] * metric_values[k]
                        )
                        pairs_per_solver[j].append((i, x_value, y_value))
                        pair_instance_values[j].setdefault(i, []).append(y_value)
                        pair_instance_x_values[j][i] = x_value

    bounds_by_pair = _collect_gurobi_bounds(
        library,
        instance_ids,
        solver_model_combinations_dict,
        selected_bound_pairs,
        problem_name,
        library_number,
        negator,
    )
    if normalize:
        (
            pairs_per_solver,
            pair_instance_values,
            pairs_infeasible,
            bounds_by_pair,
        ) = _normalize_instance_plot_data(
            pairs_per_solver,
            pair_instance_values,
            pairs_infeasible,
            bounds_by_pair,
        )
    elif relative_to_best:
        (
            pairs_per_solver,
            pair_instance_values,
            pairs_infeasible,
            bounds_by_pair,
        ) = _relative_to_best_plot_data(
            pairs_per_solver, pair_instance_values, pairs_infeasible, bounds_by_pair
        )

    scatters = []
    for j in range(len(solver_model_combinations)):
        x_values = [point[1] for point in pairs_per_solver[j]]
        y_values = [point[2] for point in pairs_per_solver[j]]
        handle = _plot_solver_series_with_range_band(
            ax,
            x_values,
            y_values,
            instance_to_values=pair_instance_values[j],
            instance_to_x=pair_instance_x_values[j],
            color=colormap[solver_model_combinations[j]],
            marker=marker_map[solver_model_combinations[j]],
            s=s,
            alpha=alpha,
            connect_points=connect_points,
            line_style=line_style,
            line_width=line_width,
            marker_size=marker_size,
            use_range_band=use_range_band,
            range_band_alpha=range_band_alpha,
            range_line_width=range_line_width,
            show_repeat_points_with_band=show_repeat_points_with_band,
        )
        if handle is not None:
            scatters.append(handle)

    bound_handles, displayed_bound_pairs = _draw_instance_bound_lines(
        ax,
        bounds_by_pair,
        colormap,
        slot_borders,
        line_style=bounds_line_style,
        line_width=bounds_line_width,
        alpha=bounds_alpha,
    )

    if pairs_infeasible:
        ax.scatter(
            [point[1] for point in pairs_infeasible],
            [point[2] for point in pairs_infeasible],
            c="red",
            marker="x",
            s=alert_symbol_area,
            linewidths=1.4,
        )
    if pairs_nosol:
        ax.scatter(
            [pairs_nosol[p][0] for p in range(len(pairs_nosol))],
            [pairs_nosol[p][1] for p in range(len(pairs_nosol))],
            c="black",
            marker="x",
            s=alert_symbol_area,
            linewidths=1.4,
        )
    displayed_pairs = [
        solver_model_combinations[j]
        for j in range(len(solver_model_combinations))
        if pairs_per_solver[j]
    ]
    legend_handles = [*scatters, *bound_handles]
    legend_labels = [
        *_display_labels(displayed_pairs, label_map),
        *_display_bound_labels(displayed_bound_pairs, label_map),
    ]
    if legend_handles:
        legend_config = _apply_legend(
            ax,
            legend_handles,
            legend_labels,
            text_sizes["legend_font_size"],
            kwargs,
        )
    else:
        legend_config = _resolve_legend_config(kwargs)
    ax.set_title(
        title,
        loc="center",
        pad=20,
        fontdict={"fontsize": text_sizes["title_font_size"]},
    )
    ax.set_xlabel(kwargs.get("xlabel", ""), fontsize=text_sizes["x_label_font_size"])
    ax.set_ylabel(
        kwargs.get("ylabel", "metric value"), fontsize=text_sizes["y_label_font_size"]
    )
    _apply_y_scale(ax, kwargs)
    _apply_y_tick_format(ax, kwargs)
    _apply_instance_axis(ax, instance_ids, slot_borders, kwargs, text_sizes, layout)
    ax.tick_params(axis="y", labelsize=text_sizes["y_tick_font_size"])
    ax.margins(x=0)
    ax.set_xlim(0.0, 1.0)
    if normalize:
        ax.set_ylim(0.0, 1.0)
    if layout["show_horizontal_grid"]:
        ax.grid(
            axis="y",
            color="#D9D9D9",
            linewidth=layout["grid_line_width"],
            alpha=layout["grid_alpha"],
        )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#808080")
    ax.spines["bottom"].set_color("#808080")

    solutions_path = (
        f"qubo_library/data/usecases/{problem_name}/Solutions/Library_{library_number}/"
    )
    plt.gcf().set_size_inches(dimensions[0], dimensions[1])
    plt.tight_layout(rect=legend_config["tight_layout_rect"])
    if save_figure:
        _save_current_figure(solutions_path, filename, file_formats, dpi)
    if show_figure:
        plt.show()
    else:
        plt.close()


def visualize_library_results_on_axis(
    problem_name: ProblemName, library_number: int, ax, **kwargs
):
    """
    Embedded variant of visualize_library_results using a provided matplotlib axis.

    Parameters
    ----------
    problem_name : ProblemName
    library_number : int
    ax : matplotlib.axes.Axes
    kwargs : dict
        Supports the same plotting-relevant kwargs as visualize_library_results,
        in particular y (pair -> metric), negator, s, colormap, color_list,
        marker_list/symbol_list, symbol_size, connect_points,
        connect_range_band/range_band, range_band_alpha,
        normalize (per-instance min-max scaling; constant ranges map to 0.5),
        relative_to_best (percentage of best feasible observed value per instance),
        range_line_width, show_repeat_points_with_band,
        bounds/bound_solvers,
        bounds_line_width/bound_line_width,
        bounds_alpha/bound_alpha,
        bounds_line_style/bound_line_style,
        y_scale/yscale,
        y_symlog_linthresh/symlog_linthresh,
        y_tick_format (plain/scientific/engineering),
        compact_y_ticks,
        y_scientific_power,
        instance_group_by, max_x_ticks, separator_line_width,
        show_horizontal_grid, legend_position and
        title_font_size/legend_font_size/x_tick_font_size/x_label_font_size/y_label_font_size.

    Returns
    -------
    dict
        Lightweight summary statistics for GUI text output.
    """
    library, information = read_library_return_solutions(problem_name, library_number)
    instance_ids = _sorted_instance_keys(library)
    num_instances = len(instance_ids)

    if num_instances == 0:
        ax.set_title(f"No instances in {problem_name.value} library_{library_number}")
        return {"num_instances": 0, "num_pairs": 0, "points_per_pair": {}}

    s = kwargs.get("s", 28 if num_instances <= 20 else 12)
    alpha = kwargs.get("alpha", 0.9)
    negate = kwargs.get("negator", {})
    solver_model_combinations = information["solver_model_combinations"]
    solver_model_combinations_dict = {
        pair: {
            "solver_title": ast.literal_eval(pair)[0],
            "solver_name": information["solvers"][ast.literal_eval(pair)[0]],
            "model_name": information.get("model_names_by_pair", {}).get(
                pair, ast.literal_eval(pair)[1]
            ),
            "model_title": ast.literal_eval(pair)[1],
        }
        for pair in solver_model_combinations
    }
    y = kwargs.get("y", {pair: "values" for pair in solver_model_combinations})
    label_map = kwargs.get("label_map", None)
    negator = {pair: 1 for pair in solver_model_combinations}
    for pair in negate:
        negator[pair] = negate[pair]

    width = 1
    num_pairs = len(solver_model_combinations)
    slot_width = width / num_instances
    slot_borders = [i * slot_width for i in range(num_instances + 1)]
    solver_gap = slot_width / (num_pairs + 1) if num_pairs > 0 else 0

    pairs_nosol = []
    pairs_infeasible = []
    colormap, marker_map = _resolve_plot_styles(solver_model_combinations, kwargs)
    connect_points = kwargs.get(
        "connect_points", kwargs.get("connect_with_lines", False)
    )
    line_style = kwargs.get("line_style", "-")
    line_width = kwargs.get("line_width", 1.2)
    bounds_request = kwargs.get("bounds", kwargs.get("bound_solvers"))
    selected_bound_pairs = _resolve_bound_pairs(
        solver_model_combinations, solver_model_combinations_dict, bounds_request
    )
    bounds_line_style = kwargs.get(
        "bounds_line_style", kwargs.get("bound_line_style", "-")
    )
    bounds_line_width = kwargs.get(
        "bounds_line_width", kwargs.get("bound_line_width", 2.0)
    )
    bounds_alpha = kwargs.get("bounds_alpha", kwargs.get("bound_alpha", 0.95))
    normalize = bool(kwargs.get("normalize", False))
    relative_to_best = bool(kwargs.get("relative_to_best", False))
    if normalize and relative_to_best:
        raise ValueError("normalize and relative_to_best cannot both be enabled.")
    use_range_band = kwargs.get("connect_range_band", kwargs.get("range_band", True))
    range_band_alpha = kwargs.get("range_band_alpha", kwargs.get("band_alpha", 0.5))
    range_line_width = kwargs.get(
        "range_line_width", kwargs.get("band_line_width", max(0.8, line_width * 0.85))
    )
    show_repeat_points_with_band = kwargs.get("show_repeat_points_with_band", False)
    layout = _resolve_plot_layout(kwargs, max(5.0, s**0.5))
    text_sizes = _resolve_text_sizes(
        kwargs, default_title_size=12, default_legend_size=9
    )
    marker_size = layout["symbol_size"]
    alert_symbol_area = (marker_size**2) + 4
    pairs_per_solver = [[] for _ in range(num_pairs)]
    pair_instance_values = [dict() for _ in range(num_pairs)]
    pair_instance_x_values = [dict() for _ in range(num_pairs)]

    for i in range(len(instance_ids)):
        for j in range(num_pairs):
            pair = solver_model_combinations[j]
            if pair in library[instance_ids[i]] and pair in y:
                num_solutions = len(library[instance_ids[i]][pair]["has_solution"])
                for k in range(num_solutions):
                    x_value = slot_borders[i] + (j + 1) * solver_gap
                    metric_key = _resolve_metric_key(
                        library[instance_ids[i]][pair],
                        y[pair],
                    )
                    if (
                        metric_key.startswith("@")
                        and library[instance_ids[i]][pair][metric_key][k] == -1
                    ):
                        continue
                    if (
                        not library[instance_ids[i]][pair]["has_solution"][k]
                        or library[instance_ids[i]][pair]["values"][k] is None
                    ):
                        y_value = 0
                        pairs_nosol.append((x_value, y_value))
                    elif not library[instance_ids[i]][pair]["feasible"][k]:
                        y_value = (
                            negator[pair]
                            * library[instance_ids[i]][pair][metric_key][k]
                        )
                        pairs_infeasible.append((i, x_value, y_value))
                    else:
                        y_value = (
                            negator[pair]
                            * library[instance_ids[i]][pair][metric_key][k]
                        )
                        pairs_per_solver[j].append((i, x_value, y_value))
                        pair_instance_values[j].setdefault(i, []).append(y_value)
                        pair_instance_x_values[j][i] = x_value

    bounds_by_pair = _collect_gurobi_bounds(
        library,
        instance_ids,
        solver_model_combinations_dict,
        selected_bound_pairs,
        problem_name,
        library_number,
        negator,
    )
    if normalize:
        (
            pairs_per_solver,
            pair_instance_values,
            pairs_infeasible,
            bounds_by_pair,
        ) = _normalize_instance_plot_data(
            pairs_per_solver,
            pair_instance_values,
            pairs_infeasible,
            bounds_by_pair,
        )
    elif relative_to_best:
        (
            pairs_per_solver,
            pair_instance_values,
            pairs_infeasible,
            bounds_by_pair,
        ) = _relative_to_best_plot_data(
            pairs_per_solver, pair_instance_values, pairs_infeasible, bounds_by_pair
        )

    scatters = []
    for j in range(len(solver_model_combinations)):
        x_values = [point[1] for point in pairs_per_solver[j]]
        y_values = [point[2] for point in pairs_per_solver[j]]
        scatter = _plot_solver_series_with_range_band(
            ax,
            x_values,
            y_values,
            instance_to_values=pair_instance_values[j],
            instance_to_x=pair_instance_x_values[j],
            color=colormap[solver_model_combinations[j]],
            marker=marker_map[solver_model_combinations[j]],
            s=s,
            alpha=alpha,
            connect_points=connect_points,
            line_style=line_style,
            line_width=line_width,
            marker_size=marker_size,
            use_range_band=use_range_band,
            range_band_alpha=range_band_alpha,
            range_line_width=range_line_width,
            show_repeat_points_with_band=show_repeat_points_with_band,
        )
        if scatter is not None:
            scatters.append(scatter)

    bound_handles, displayed_bound_pairs = _draw_instance_bound_lines(
        ax,
        bounds_by_pair,
        colormap,
        slot_borders,
        line_style=bounds_line_style,
        line_width=bounds_line_width,
        alpha=bounds_alpha,
    )

    if pairs_infeasible:
        ax.scatter(
            [point[1] for point in pairs_infeasible],
            [point[2] for point in pairs_infeasible],
            c="red",
            marker="x",
            s=alert_symbol_area,
            linewidths=1.4,
        )
    if pairs_nosol:
        ax.scatter(
            [pairs_nosol[p][0] for p in range(len(pairs_nosol))],
            [pairs_nosol[p][1] for p in range(len(pairs_nosol))],
            c="black",
            marker="x",
            s=alert_symbol_area,
            linewidths=1.4,
        )

    displayed_pairs = [
        solver_model_combinations[j]
        for j in range(len(solver_model_combinations))
        if pairs_per_solver[j]
    ]
    legend_handles = [*scatters, *bound_handles]
    legend_labels = [
        *_display_labels(displayed_pairs, label_map),
        *_display_bound_labels(displayed_bound_pairs, label_map),
    ]
    if legend_handles:
        _apply_legend(
            ax,
            legend_handles,
            legend_labels,
            text_sizes["legend_font_size"],
            kwargs,
        )
    ax.set_title(
        kwargs.get("title", f"{problem_name.value} | library {library_number}"),
        fontsize=text_sizes["title_font_size"],
    )
    ax.set_xlabel(kwargs.get("xlabel", ""), fontsize=text_sizes["x_label_font_size"])
    ax.set_ylabel(
        kwargs.get("ylabel", "metric value"), fontsize=text_sizes["y_label_font_size"]
    )
    _apply_y_scale(ax, kwargs)
    _apply_y_tick_format(ax, kwargs)

    _apply_instance_axis(ax, instance_ids, slot_borders, kwargs, text_sizes, layout)
    ax.tick_params(axis="y", labelsize=text_sizes["y_tick_font_size"])
    ax.margins(x=0)
    ax.set_xlim(0.0, 1.0)
    if normalize:
        ax.set_ylim(0.0, 1.0)
    if layout["show_horizontal_grid"]:
        ax.grid(
            axis="y",
            color="#D9D9D9",
            linewidth=layout["grid_line_width"],
            alpha=layout["grid_alpha"],
        )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#808080")
    ax.spines["bottom"].set_color("#808080")

    points_per_pair = {
        solver_model_combinations[j]: len(pairs_per_solver[j])
        for j in range(len(solver_model_combinations))
    }
    return {
        "num_instances": num_instances,
        "num_pairs": len(solver_model_combinations),
        "points_per_pair": points_per_pair,
        "num_infeasible": len(pairs_infeasible),
        "num_no_solution": len(pairs_nosol),
    }


# TODO : Not generic, fix.
def visualize_library_results_aggregated(
    problem_name: ProblemName, library_number: int, **kwargs
):
    library, information = read_library_return_solutions(problem_name, library_number)
    instance_names = _sorted_instance_keys(library)

    save_figure = kwargs.get("save_figure", True)
    dimensions = kwargs.get("dimensions", (21, 9))
    dpi = kwargs.get("dpi", 800)

    negate = kwargs.get("negator", {})
    # solvers = information['solvers']
    solvers = ["GurobiSolver", "DWaveQuantumSolver", "SimulatedAnnealingSolver"]
    y = kwargs.get("y", {solver: "values" for solver in solvers})
    negator = {solver: 1 for solver in solvers}
    for solver in negate:
        negator[solver] = negate[solver]

    num_repeats = [1 for _ in range(len(solvers))]
    for solver in solvers:
        if solver in SolverType.MIP.value:
            num_repeats[solvers.index(solver)] = 1
        elif solver in SolverType.QUBO.value:
            num_repeats[solvers.index(solver)] = information["num_reruns_qubo"]

    num_pairs = len(solvers)

    pairs_nosol = []
    pairs_infeasible = []

    # num_groups is the number of different occurences of first entry in instance_names, which are tuples
    groups = sorted(
        set(
            int(instance_names[i].split(",")[0].split("(")[1])
            for i in range(len(instance_names))
        )
    )
    num_groups = len(groups)
    width = 1
    slot_width = width / num_groups
    slot_borders = [i * slot_width for i in range(num_groups + 1)]
    slot_width = width / num_groups
    solver_gap = slot_width / (num_pairs + 1)

    colors_base = ["orange", "green", "blue", "purple", "cyan", "magenta"]
    colormap = kwargs.get(
        "colormap", {solvers[j]: colors_base[j] for j in range(len(solvers))}
    )
    boxes_per_solver_and_group = {
        group: {solver: [0, []] for solver in solvers} for group in groups
    }

    for i in range(len(instance_names)):
        group = int(instance_names[i].split(",")[0].split("(")[1])
        group_index = groups.index(group)
        for j in range(num_pairs):
            x_value = slot_borders[group_index] + (j + 1) * solver_gap
            boxes_per_solver_and_group[group][solvers[j]][0] = x_value
            if solvers[j] in library[instance_names[i]]:
                num_solutions = len(
                    library[instance_names[i]][solvers[j]]["has_solution"]
                )
                for k in range(num_solutions):
                    if not library[instance_names[i]][solvers[j]]["has_solution"][k]:
                        y_value = 0
                        pairs_nosol.append((x_value, y_value))
                    elif not library[instance_names[i]][solvers[j]]["feasible"][k]:
                        y_value = (
                            negator[solvers[j]]
                            * library[instance_names[i]][solvers[j]][y[solvers[j]]][k]
                        )
                        pairs_infeasible.append((x_value, y_value))
                    else:
                        y_value = (
                            negator[solvers[j]]
                            * library[instance_names[i]][solvers[j]][y[solvers[j]]][k]
                        )
                        boxes_per_solver_and_group[group][solvers[j]][1].append(y_value)

    scatters = []
    for j in range(len(solvers)):
        for group in groups:
            if len(boxes_per_solver_and_group[group][solvers[j]][1]) > 0:
                scatters.append(
                    plt.scatter(
                        [boxes_per_solver_and_group[group][solvers[j]][0]],
                        [
                            sum(boxes_per_solver_and_group[group][solvers[j]][1])
                            / len(boxes_per_solver_and_group[group][solvers[j]][1])
                        ],
                        c=colormap[solvers[j]],
                        s=40,
                    )
                )

    plt.legend(tuple(scatters), tuple(solvers), ncol=3, loc="upper left", fontsize=10)
    plt.title(
        f"{y} {problem_name} library_{library_number}",
        loc="center",
        pad=20,
        fontdict={"fontsize": 10},
    )
    y_scale = str(kwargs.get("y_scale", kwargs.get("yscale", "linear"))).strip().lower()
    if y_scale == "log":
        plt.yscale("log", nonpositive="clip")
    elif y_scale == "symlog":
        linthresh = kwargs.get(
            "y_symlog_linthresh", kwargs.get("symlog_linthresh", 1.0)
        )
        plt.yscale("symlog", linthresh=linthresh)
    else:
        plt.yscale("linear")
    if plt.gca().get_yscale() == "linear":
        compact_y_ticks = bool(kwargs.get("compact_y_ticks", False))
        y_tick_format = (
            str(
                kwargs.get("y_tick_format", kwargs.get("y_axis_number_format", "plain"))
            )
            .strip()
            .lower()
        )
        if compact_y_ticks and y_tick_format == "plain":
            y_tick_format = "scientific"
        if y_tick_format in {"sci", "scientific"}:
            power = kwargs.get("y_scientific_power", kwargs.get("y_sci_power"))
            formatter = ScalarFormatter(useMathText=True)
            formatter.set_scientific(True)
            if power is None:
                formatter.set_powerlimits((0, 0))
                plt.ticklabel_format(
                    axis="y", style="sci", scilimits=(0, 0), useMathText=True
                )
            else:
                power = int(power)
                formatter.set_powerlimits((power, power))
                plt.ticklabel_format(
                    axis="y", style="sci", scilimits=(power, power), useMathText=True
                )
            plt.gca().yaxis.set_major_formatter(formatter)
        elif y_tick_format in {"eng", "engineering"}:
            unit = str(kwargs.get("y_eng_unit", ""))
            sep = str(kwargs.get("y_eng_sep", ""))
            plt.gca().yaxis.set_major_formatter(EngFormatter(unit=unit, sep=sep))
        else:
            formatter = ScalarFormatter(useMathText=False)
            formatter.set_scientific(False)
            plt.gca().yaxis.set_major_formatter(formatter)
    ticklabels = []
    for i in range(len(groups)):
        ticklabel = groups[i]
        ticklabels.append(ticklabel)
    plt.xticks(
        [-1 / (num_groups * 2) + i * 1 / num_groups for i in range(1, num_groups + 1)],
        ticklabels,
        rotation="horizontal",
        fontsize=8,
    )
    for border in slot_borders[1:-1]:
        plt.axvline(x=border, color="silver", lw=0.3)
    plt.xlim(0.0, 1.0)
    plt.margins(x=0)

    solutions_path = (
        f"qubo_library/data/usecases/{problem_name}/Solutions/Library_{library_number}/"
    )
    plt.gcf().set_size_inches(dimensions[0], dimensions[1])
    if save_figure:
        plt.savefig(f"{solutions_path}/plot", dpi=dpi)
    plt.show()


def create_x_values_and_borders(num_instances, num_repeats: list):
    """
    Creates the x-axis dots for the values to plot.

    Parameters
    ----------
    num_instances : int
        Number of problem instances in the library.
    num_repeats : list
        _description_
    """

    width = 1
    num_pairs = len(num_repeats)
    slot_width = width / num_instances
    slot_left_borders = [0] + [i * slot_width for i in range(num_instances + 1)]
    slot_width = width / num_instances
    solver_gap = slot_width / (num_pairs + 1)
    x_values = []

    for j in range(num_pairs):
        x_values_solver = []
        for i in range(num_instances):

            pos = slot_left_borders[i + 1] + (j + 1) * solver_gap
            x_values_solver += [pos for _ in range(num_repeats[j])]

        x_values += [x_values_solver]
    return x_values, slot_left_borders[1:]
