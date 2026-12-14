# -*- coding: utf-8 -*-

from fpylll import IntegerMatrix, LLL, FPLLL
from g6k import Siever, SieverParams
from g6k.algorithms.bkz import pump_n_jump_bkz_tour
from g6k.algorithms.pump import pump
from g6k.utils.stats import dummy_tracer


def make_basis(d):
    FPLLL.set_random_seed(1337)
    return LLL.reduction(IntegerMatrix.random(d, "qary", k=d//2, bits=10))


def test_lll_below_stale_rows():
    # the insertions of the pump leave the GSO of rows 25..34 stale
    d = 60
    g6k = Siever(make_basis(d), SieverParams(threads=1), seed=0x1337)
    g6k.lll(0, d)
    g6k.update_gso(0, d)
    pump(g6k, dummy_tracer, 0, 25, 5, down_sieve=True)
    g6k.lll(35, d)


def test_dual_lll_after_bkz_tour():
    # after a dual tour the GSO of the rows above the block of lll(0, 20) is stale
    d = 60
    g6k = Siever(make_basis(d), SieverParams(threads=1, dual_mode=True), seed=0x1337)
    pump_n_jump_bkz_tour(g6k, dummy_tracer, 20)
    g6k.lll(0, 20)
