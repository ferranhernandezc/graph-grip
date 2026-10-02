
from pathlib import Path

import pytest
import yaml

from graph_grip.utils import distance_in_donut, donut_graph, get_donut_modulo_number


@pytest.fixture()
def width():
    return 4


@pytest.fixture()
def k_range():
    return 10

DATA_FILE = Path(__file__).parent / "data_utils.yaml"


class TestUtils:

    def test_donut_graph(self, width, k_range):

        with open(DATA_FILE) as file:
            data = yaml.load(file, Loader=yaml.FullLoader)
            donut_edge_set = data["donut_edge_set"]

        new_donut_edge_index = donut_graph(width, k_range)

        new_donut_edge_set = {(u.item(), v.item()) for u, v in zip(new_donut_edge_index[0], new_donut_edge_index[1], strict=True)}

        bi_donut_edge_set = donut_edge_set.union({(v,u) for (u,v) in donut_edge_set})

        assert bi_donut_edge_set == new_donut_edge_set, f"Generated donut graph edges do not match the ground truth, there are {max(len(donut_edge_set), len(new_donut_edge_set)) - len(donut_edge_set.intersection(new_donut_edge_set))} differing elements out of {len(donut_edge_set)}"

    def test_donut_distance(self, width, k_range):

        modulo_number = get_donut_modulo_number(width, k_range)

        with open(DATA_FILE) as file:
            data = yaml.load(file, Loader=yaml.FullLoader)
            donut_distances_dict: dict[int, dict[int, int]] = data["donut_distances_dict"]

        for u, dists in donut_distances_dict.items():
            for v, dist in dists.items():
                assert dist == distance_in_donut(u, v, modulo_number), f"Distance between nodes {u} and {v} is computed as {distance_in_donut(u, v, modulo_number)} when it should be {dist}"
