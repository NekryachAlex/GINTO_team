"""Load the 15 scale-1 contours: 1..12 train, 13..15 test."""
from pathlib import Path
import numpy as np
from multipinn.geometry.domain_2d import Polygon

BODIES_DIR = Path(__file__).resolve().parent / 'bodies'

def list_bodies():
    return [BODIES_DIR / f'polygon_{i}_scale_1.0.txt' for i in range(1, 16)]

def train_bodies():
    return list_bodies()[:12]

def test_bodies():
    return list_bodies()[12:]

def load_vertices(path):
    vertices = np.loadtxt(path, usecols=(0, 1))
    if np.array_equal(vertices[0], vertices[-1]):
        vertices = vertices[:-1]
    return vertices

def load_polygon(path):
    return Polygon(load_vertices(path))
