
# for arbitrary set of unitary operators or prefix product array
def calculate_cost_general(
    cost_per_task: float,
    cost_per_shot: float,
    epsilon: float,
    method: str,
    true_value: float,
    M: int,
    ) -> float:
    if method == "HT":
        num_tasks = M
        num_shots = (1 - true_value**2) / (epsilon**2)
    elif method == "PHT":
        if M <= 1:
            raise ValueError("M must be greater than 1 for PHT method.")
        num_tasks = 1
        num_shots = (M - true_value**2) / (epsilon**2)
    else:
        raise ValueError(f"Unknown method: {method}")
    return num_tasks * (cost_per_task + num_shots * cost_per_shot)


method_list = [
    "HT", 
    "PHT"
]
method_colors_list = [
    "#ffc952",
    "#ff7473"
]
