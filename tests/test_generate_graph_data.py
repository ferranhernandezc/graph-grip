# import numpy as np

# from generate_graph_data import _boltzmann_probabilities, _solve_boltzmann_center


# def test_boltzmann_sampling_preserves_target_mean():
#     support = np.arange(2, 11)
#     target_mean = 5.5

#     for stdev in (0.5, 1.5, 3.0):
#         center = _solve_boltzmann_center(support, target_mean, stdev)
#         probs = _boltzmann_probabilities(support, center, stdev)
#         actual_mean = float(np.sum(support * probs))

#         assert np.isclose(actual_mean, target_mean, atol=1e-10)
