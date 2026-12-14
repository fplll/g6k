# -*- coding: utf-8 -*-

from fpylll import IntegerMatrix, LLL, FPLLL
from g6k import Siever


def make_siever(d):
    FPLLL.set_random_seed(1337)
    A = LLL.reduction(IntegerMatrix.random(d, "qary", k=d//2, bits=30))
    return Siever(A, seed=0x1337)


def test_move_context_left():
    # new l is smaller than the old ll, as when a pump at kappa=0 follows one at a larger kappa
    d = 40
    g6k = make_siever(d)
    g6k.initialize_local(30, 35, d)
    g6k()
    g6k.initialize_local(0, 5, d)
    assert (g6k.ll, g6k.l, g6k.r) == (0, 5, d)
    g6k.initialize_local(30, 35, d)
    g6k()
    g6k.initialize_local(0, 5, d-1)
    assert (g6k.ll, g6k.l, g6k.r) == (0, 5, d-1)


def test_empty_context_at_end():
    # l == r == full_n is accepted by initialize_local, see machine.LeftProgressiveSieve
    d = 40
    g6k = make_siever(d)
    g6k.initialize_local(0, d, d)
    assert (g6k.l, g6k.r, g6k.n) == (d, d, 0)
    for _ in range(20):
        g6k.extend_left(1)
    g6k()
    assert (g6k.l, g6k.r, g6k.n) == (d-20, d, 20)
