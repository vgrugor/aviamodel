"""Профілі: читання .dat, нормалізація, інтерполяція, бібліотека."""

from .geometry import STATIONS, Airfoil, AirfoilError, cosine_stations, interpolate
from .io import parse_dat, read_dat
from .library import AirfoilLibrary, check_project_airfoils
from .naca import naca4
from .polar import Polar
from .xfoil import PolarRequest, XfoilError, XfoilNotFound, XfoilTimeout, compute_polar

__all__ = [
    "STATIONS",
    "Airfoil",
    "AirfoilError",
    "AirfoilLibrary",
    "check_project_airfoils",
    "cosine_stations",
    "interpolate",
    "naca4",
    "Polar",
    "PolarRequest",
    "XfoilError",
    "XfoilNotFound",
    "XfoilTimeout",
    "compute_polar",
    "parse_dat",
    "read_dat",
]
