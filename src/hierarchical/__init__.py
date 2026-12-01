"""Frozen driving skills and duration-aware hierarchical racing."""
from sys import float_info


COEFFICIENT_COSTS = ("temporal_cost", "sparsity_cost", "magnitude_cost")
REGULARIZATION_COSTS = ("decision_cost", *COEFFICIENT_COSTS)
ENTROPY_COEFFICIENTS = ("routing_entropy_coef", "duration_entropy_coef")
ENTROPY_SETTINGS = (*ENTROPY_COEFFICIENTS, "normalize_layer_entropy")
_COEFFICIENT_CONVENTIONS = {
    "temporal_cost": "macro_start_l1_execution_vector_including_base_mean_over_layers_first_macro_zero",
    "sparsity_cost": "per_ll_convex_one_minus_sum_squared_including_base_else_mean_absolute_specialists",
    "magnitude_cost": "per_ll_mean_squared_specialists",
}


def high_level_reward_contract(hierarchy):
    """Validate costs and record the enabled high-level learning objective."""
    regularization = hierarchy.get("regularization", {})
    if not isinstance(regularization, dict):
        raise ValueError("hierarchical.regularization must be a mapping")
    costs = {}
    for key in REGULARIZATION_COSTS:
        cost = regularization.get(key, 0)
        if type(cost) not in (int, float) or not 0 <= cost <= float_info.max:
            raise ValueError(f"hierarchical.regularization.{key} must be finite and nonnegative")
        if cost:
            costs[key] = float(cost)
    if not costs:
        return None
    if (not hierarchy.get("enabled", True)
            or hierarchy.get("selector", {}).get("type", "learned") != "learned"):
        raise ValueError("High-level regularization requires enabled hierarchical routing with a learned selector")
    coefficient_penalties = {key: value for key, value in _COEFFICIENT_CONVENTIONS.items() if key in costs}
    if not coefficient_penalties:
        return {**costs, "convention": "discounted_ll_sum_minus_cost_at_macro_start_v1"}
    if hierarchy.get("composition", {}).get("distribution", "categorical") == "categorical":
        raise ValueError("Coefficient regularization requires learned continuous composition")
    return {
        **costs,
        "convention": "discounted_ll_sum_minus_decision_and_coefficient_costs_v1",
        "coefficient_penalties": coefficient_penalties,
        "accounting": "execution_coefficients_mean_over_layers_decision_at_macro_start_"
                      "per_ll_terms_discounted_over_actual_duration_global_discount_at_macro_start",
    }


def validate_entropy_settings(hierarchy):
    """Return the explicit optimizer settings independently of macro rewards."""
    regularization = hierarchy.get("regularization", {})
    if not isinstance(regularization, dict):
        raise ValueError("hierarchical.regularization must be a mapping")
    settings = {key: regularization[key] for key in ENTROPY_SETTINGS if key in regularization}
    if not settings:
        return settings
    if (not hierarchy.get("enabled", True)
            or hierarchy.get("selector", {}).get("type", "learned") != "learned"):
        raise ValueError("Entropy overrides require enabled hierarchical routing with a learned selector")
    for key in ENTROPY_COEFFICIENTS:
        if key in settings:
            value = settings[key]
            if type(value) not in (int, float) or not 0 <= value <= float_info.max:
                raise ValueError(f"hierarchical.regularization.{key} must be finite and nonnegative")
    if "duration_entropy_coef" in settings and hierarchy.get("duration_mode", "fixed") != "learned":
        raise ValueError("duration_entropy_coef requires learned duration")
    normalize = settings.get("normalize_layer_entropy", False)
    if type(normalize) is not bool:
        raise ValueError("normalize_layer_entropy must be boolean")
    if normalize and hierarchy.get("composition", {}).get("granularity", "global") != "layerwise":
        raise ValueError("normalize_layer_entropy requires layer-wise composition")
    return settings
