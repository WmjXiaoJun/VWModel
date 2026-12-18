import numpy as np

from vwmodel.factory.contact_label import contact_matrix


def test_touching_boxes():
    pos = np.array([[0, 0, 0.25], [0.5, 0, 0.25]], np.float64)
    quat = np.array([[1, 0, 0, 0], [1, 0, 0, 0]], np.float64)
    half = np.array([[0.25, 0.25, 0.25], [0.25, 0.25, 0.25]], np.float64)
    c = contact_matrix(pos, quat, half)
    assert c[0, 1] and c[1, 0]


def test_far_boxes():
    pos = np.array([[0, 0, 0.25], [2.0, 0, 0.25]], np.float64)
    quat = np.array([[1, 0, 0, 0], [1, 0, 0, 0]], np.float64)
    half = np.array([[0.25, 0.25, 0.25], [0.25, 0.25, 0.25]], np.float64)
    c = contact_matrix(pos, quat, half)
    assert not c[0, 1]


def test_rotated_box():
    # a 45 deg rotated box reaches further along x, so it touches sooner
    c22, s22 = np.cos(np.pi / 8), np.sin(np.pi / 8)   # 45 deg about z
    pos = np.array([[0, 0, 0.35], [0.58, 0, 0.35]], np.float64)
    quat = np.array([[c22, 0, 0, s22], [1, 0, 0, 0]], np.float64)
    half = np.array([[0.25, 0.25, 0.25], [0.25, 0.25, 0.25]], np.float64)
    c = contact_matrix(pos, quat, half)
    assert c[0, 1]
