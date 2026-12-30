from astra_lab.service import single_instance


def test_only_one_copy_can_hold_the_lock():
    a = single_instance(48799); assert a is not None
    assert single_instance(48799) is None
    a.close(); b = single_instance(48799); assert b is not None; b.close()
