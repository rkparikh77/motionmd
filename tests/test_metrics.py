"""Tests for biomechanical metric computations."""

import numpy as np
import pytest
from motionmd.metrics import joint_angle, symmetry_index, angular_velocity


def test_joint_angle_right_angle():
    # L-shape: A=(0,1), B=(0,0), C=(1,0) -> 90 degrees
    a = np.array([0.0, 1.0])
    b = np.array([0.0, 0.0])
    c = np.array([1.0, 0.0])
    assert abs(joint_angle(a, b, c) - 90.0) < 1e-4


def test_joint_angle_straight():
    # Straight line: 180 degrees
    a = np.array([-1.0, 0.0])
    b = np.array([0.0, 0.0])
    c = np.array([1.0, 0.0])
    assert abs(joint_angle(a, b, c) - 180.0) < 1e-2


def test_symmetry_index_symmetric():
    assert abs(symmetry_index(10.0, 10.0)) < 1e-6


def test_symmetry_index_direction():
    si = symmetry_index(10.0, 20.0)
    assert si > 0  # right dominant -> positive


def test_angular_velocity_constant():
    # Linearly increasing angle -> constant velocity
    angles = np.array([0.0, 10.0, 20.0, 30.0])
    timestamps = np.array([0.0, 1.0, 2.0, 3.0])
    vel = angular_velocity(angles, timestamps)
    assert vel[0] == 0.0
    assert np.allclose(vel[1:], 10.0)
