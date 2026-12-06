import pytest

from motorsound.datasets import find_machine_dirs, split_machine


def test_find_and_split(synth_root):
    dirs = find_machine_dirs(synth_root)
    assert [d.name for d in dirs] == ["id_00"]
    sp = split_machine(dirs[0], seed=0)
    assert sp.name == "motor/id_00"
    assert len(sp.test_abnormal) == len(sp.test_normal) == 9
    assert len(sp.train_normal) == 21
    assert not set(sp.train_normal) & set(sp.test_normal)
    assert list(sp.test_labels) == [0] * 9 + [1] * 9


def test_split_needs_both_folders(tmp_path):
    (tmp_path / "m" / "id_00" / "normal").mkdir(parents=True)
    (tmp_path / "m" / "id_00" / "abnormal").mkdir()
    with pytest.raises(ValueError):
        split_machine(tmp_path / "m" / "id_00")
