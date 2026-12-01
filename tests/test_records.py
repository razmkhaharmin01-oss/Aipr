"""MutationRecord parsing (one-letter, three-letter, rejects invalid)."""
import pytest

from thermorank.data.records import MutationParseError, MutationRecord, mutation_from_3letter


def test_basic_one_letter():
    r = MutationRecord("1A0FA", "S11A", -1.8)
    assert (r.wt, r.pos, r.mt) == ("S", 11, "A")
    assert r.key == ("1A0FA", "S11A")


def test_three_letter_conversion():
    assert mutation_from_3letter("Ser11Ala") == "S11A"
    assert mutation_from_3letter("ala11gly") == "A11G"


def test_rejects_wt_equals_mut():
    with pytest.raises(MutationParseError):
        MutationRecord("p", "S11S")


def test_rejects_nonstandard_residue():
    with pytest.raises(MutationParseError):
        MutationRecord("p", "B11A")  # B not in the 20-letter alphabet


def test_rejects_multi_point_and_bad_positions():
    with pytest.raises(MutationParseError):
        MutationRecord("p", "S11A-G15A")
    with pytest.raises(MutationParseError):
        MutationRecord("p", "S0A")  # position must be >= 1
    with pytest.raises(MutationParseError):
        MutationRecord("p", "S-11A")
    with pytest.raises(MutationParseError):
        MutationRecord("p", "S11")  # no mutant residue


def test_three_letter_rejects_garbage():
    with pytest.raises(MutationParseError):
        mutation_from_3letter("Xyz11Abc")
    with pytest.raises(MutationParseError):
        mutation_from_3letter("11A")
