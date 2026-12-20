"""Optional CUDA search kernels. Imported only by the Triton backend."""

import torch
import triton
import triton.language as tl


@triton.jit
def _terminal_scores(states, adj, scores, N: tl.constexpr, BLOCK: tl.constexpr):
    # Each board has its own control flow, including an inexpensive live-board exit.
    row = tl.program_id(0)
    start = states + row * (2 * N + 4)
    if tl.load(start + 2 * N + 1) < 2:
        tl.store(scores + row, 0.0)
    else:
        v = tl.arange(0, BLOCK)
        inside = v < N
        board = tl.load(start + v, inside, other=0)
        a = tl.load(adj + 3 * v, inside, other=0)
        b = tl.load(adj + 3 * v + 1, inside, other=0)
        c = tl.load(adj + 3 * v + 2, inside, other=0)
        reach = tl.where(board > 0, 1, tl.where(board < 0, 2, 0))
        # Propagate until stable, including winding empty corridors.
        changed = tl.full((), 1, tl.int32)
        while changed != 0:
            near = tl.gather(reach, a, axis=0) | tl.gather(reach, b, axis=0) | tl.gather(reach, c, axis=0)
            updated = tl.where(inside & (board == 0), reach | near, reach)
            changed = tl.max((reach != updated).to(tl.int32), axis=0)
            reach = updated
        points = (reach == 1).to(tl.int32) - (reach == 2).to(tl.int32)
        tl.store(scores + row, tl.sum(points, axis=0))


def terminal_scores(state, adj):
    n = adj.shape[0]
    scores = torch.empty(len(state), device=state.device, dtype=torch.float32)
    _terminal_scores[(len(state),)](state.contiguous(), adj, scores, n,
                                    triton.next_power_of_2(n), num_warps=1)
    return scores


@triton.jit
def _select_leaf(links, probs, visits, totals, parents, moves, C: tl.constexpr,
                 SLOTS: tl.constexpr, ACTIONS: tl.constexpr, BLOCK: tl.constexpr):
    # One program per candidate tree. All actions compete in parallel, and
    # traversal ends at the first unexpanded edge of this particular tree.
    row = tl.program_id(0)
    actions = tl.arange(0, BLOCK)
    valid = actions < ACTIONS
    base = row * SLOTS
    parent = tl.full((), 0, tl.int32)
    choice = tl.full((), 0, tl.int32)
    active = tl.full((), 1, tl.int32)
    while active != 0:
        offset = (base + parent) * ACTIONS
        child = tl.load(links + offset + actions, valid, other=0).to(tl.int32)
        p = tl.load(probs + offset + actions, valid, other=0.0)
        count = tl.load(visits + base + child, child != 0, other=0.0)
        total = tl.load(totals + base + child, child != 0, other=0.0)
        q = tl.div_rn(-total, tl.maximum(count, 1.0))
        scale = C * tl.sqrt(tl.load(visits + base + parent))
        score = q + tl.div_rn(scale * p, 1.0 + count)
        choice = tl.argmax(tl.where(p == 0.0, -1.0e9, score), axis=0)
        nxt = tl.load(links + offset + choice).to(tl.int32)
        parent = tl.where(nxt == 0, parent, nxt)
        active = (nxt != 0).to(tl.int32)
    tl.store(parents + row, parent)
    tl.store(moves + row, choice)


def select_leaf(links, probs, visits, totals, c_puct):
    rows, slots, actions = links.shape
    parents = links.new_empty(rows)
    moves = links.new_empty(rows)
    _select_leaf[(rows,)](links, probs, visits, totals, parents, moves, c_puct,
                          slots, actions, triton.next_power_of_2(actions), num_warps=1)
    return parents, moves
