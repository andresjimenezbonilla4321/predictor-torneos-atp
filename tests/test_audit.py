"""S-01: qué aperturas se consideran un error del archivo."""
from predictor.betting.audit import suspicious


def test_swapped_and_alone():
    opened = [.30, .60, .52, .85, .85, .70]
    rest = [.68, .58, .49, .50, .50, float("nan")]
    closed = [.67, .57, .50, .55, .83, .70]
    swapped, alone = suspicious(opened, rest, closed)
    assert swapped.tolist() == [True, False, True, False, False, False]
    assert alone.tolist() == [True, False, False, True, False, False]      # la quinta aguantó hasta el cierre: era su opinión


def test_both_players_give_the_same_answer():
    p = [([.30], [.68], [.67]), ([.85], [.50], [.55]), ([.6], [.58], [.57])]
    for x in p:
        flipped = [[1 - v[0]] for v in x]
        assert [a.tolist() for a in suspicious(*x)] == [a.tolist() for a in suspicious(*flipped)]
