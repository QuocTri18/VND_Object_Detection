from scripts.build_merged_dataset import group_and_split, name_to_class_id


def test_name_to_class_id():
    cases = {"1k": 0, "2K": 1, "5000": 2, "010000": 3, "20000vnd": 4, "50 000 VND": 5,
             "100k": 6, "200.000": 7, "500000": 8, "Background": None, "money": None, "10": None}
    for name, expected in cases.items():
        assert name_to_class_id(name) == expected, name


def test_same_source_group_never_split(tmp_path):
    # 3 bản tăng cường của cùng một ảnh gốc phải nằm chung một tập.
    items = [("src/a_jpg", tmp_path / f"missing{i}.jpg", ["0 .5 .5 .5 .5"]) for i in range(3)]
    items += [(f"src/b{i}", tmp_path / f"m{i}.jpg", ["0 .5 .5 .5 .5"]) for i in range(20)]
    split_of, n_groups = group_and_split(items)
    assert n_groups == 21
    assert len({split_of[i] for i in range(3)}) == 1
