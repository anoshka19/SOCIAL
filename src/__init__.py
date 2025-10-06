# src/__init__.py
"""
Social Media Addiction Prediction Package

This package contains modules for predicting social media addiction risk
using machine learning.
"""

from .data_processing import DataProcessor
from .model_training import ModelTrainer
from .predictor import RiskPredictor

__version__ = "1.0.0"
__author__ = "Your Name"
__all__ = ['DataProcessor', 'ModelTrainer', 'RiskPredictor']