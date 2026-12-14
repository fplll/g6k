# -*- coding: utf-8 -*-

import pytest
from fpylll import IntegerMatrix
from g6k.algorithms.bkz import slide_tour as slide
from g6k.siever import Siever
from g6k.utils.stats import dummy_tracer


def test_slide_blocksize_must_divide_dimension():
    A = IntegerMatrix.random(50, "qary", k=25, bits=10)
    g6k = Siever(A)
    with pytest.raises(ValueError):
        slide(g6k, dummy_tracer, 20)
