"""Search algorithm registry."""
from .random_search import random_construct, random_construct_config
from .greedy import greedy_construct, greedy_construct_config
from .simulated_annealing import simulated_annealing, simulated_annealing_config
from .destroy_repair import destroy_repair, destroy_repair_config
from .tabu import tabu_search
from .portfolio import portfolio_search
from .evolutionary import evolutionary_search
from .sat_bridge import sat_available
from .group_orbit_search import group_orbit_search
from .exact_repair import exact_repair, exact_repair_config, close_near_miss
from .set_cover_ilp import set_cover_ilp

__all__ = [
    "random_construct",
    "random_construct_config",
    "greedy_construct",
    "greedy_construct_config",
    "simulated_annealing",
    "simulated_annealing_config",
    "destroy_repair",
    "destroy_repair_config",
    "tabu_search",
    "portfolio_search",
    "evolutionary_search",
    "sat_available",
    "group_orbit_search",
    "exact_repair",
    "exact_repair_config",
    "close_near_miss",
    "set_cover_ilp",
]
