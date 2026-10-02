import torch


def donut_graph(width: int, k_range: int):

    num_nodes = 2*(k_range+1)*width

    modulo_num = get_donut_modulo_number(width, k_range)

    edge_index = torch.zeros((2, 2*2*(k_range+1)*width**2), dtype=torch.int)

    j_edge = 0

    for u in range(num_nodes):
        start = (u - 1) % modulo_num  # first v satisfying the condition
        for v in range(start, num_nodes, modulo_num):
            edge_index[0, j_edge], edge_index[1, j_edge] = u, v
            j_edge += 1
            edge_index[0, j_edge], edge_index[1, j_edge] = v, u
            j_edge += 1
    return edge_index

def get_donut_modulo_number(width: int, k_range: int):
    return 2*(k_range+1)

def distance_in_donut(u: int, v: int, modulo_number: int):
    # We check for only paths forward in the donut
    forward_dist = abs(u - v) % modulo_number
    # Adjust in case we know there is a path back
    dist = forward_dist if forward_dist <= modulo_number//2 else modulo_number-forward_dist
    # case where they are on the same column of the donut
    if u != v and dist == 0:
        dist = 2
    return dist
