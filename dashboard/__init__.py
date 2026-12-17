"""Dashboard and automated E-Challan reporting package for RoadSentinel Vision."""

from .challan_generator import generate_challan_pdf

__all__ = ["generate_challan_pdf"]
