from benchmark.prepare_train import yolo_line


def test_yolo_obb_line_is_normalized_single_class_and_clipped():
    line = yolo_line([[0, 0], [840, 0], [840, 712], [-5, 720]])
    assert line == '0 0.000000 0.000000 1.000000 0.000000 1.000000 1.000000 0.000000 1.000000'
