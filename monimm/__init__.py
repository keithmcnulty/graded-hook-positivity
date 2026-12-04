"""Kazhdan-Lusztig and Hecke-algebra engines used by the checks of "A proof of Haiman's conjecture for hook shapes".

Only the modules these checks need are included: combinatorics (partitions, characters), kazhdan_lusztig (KL
polynomials by the standard recursion), kl_fast (compiled KL engine), kl_big / kl_extremal (extremal-pair engine),
kl_graded (Hecke class polynomials, graded traces) and ordering (Kostka numbers, Murnaghan-Nakayama characters).
The same modules are part of the code of the earlier papers in this series (arXiv:2610.39021, arXiv:2610.41555).
"""
