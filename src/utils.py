"""
Utility functions for the customer segmentation project.

This module provides helper functions for directory management, pickle serialization,
and formatting utilities used throughout the project.
"""

import os
from pathlib import Path
from typing import Any


def ensure_directory(path: str) -> None:
    """
    Create a directory and all parent directories if they don't exist.
    
    This function safely creates nested directories without raising errors
    if the directory already exists.
    
    Args:
        path (str): The directory path to create.
        
    Returns:
        None
        
    Example:
        >>> ensure_directory('outputs/figures')
        # Creates outputs/ and outputs/figures/ if they don't exist
    """
    Path(path).mkdir(parents=True, exist_ok=True)


def load_pickle(path: str) -> Any:
    """
    Load a Python object from a pickle file using joblib.
    
    Joblib is preferred over the built-in pickle module for handling
    large numpy arrays and scikit-learn objects efficiently.
    
    Args:
        path (str): The absolute or relative path to the pickle file.
        
    Returns:
        Any: The deserialized Python object.
        
    Raises:
        FileNotFoundError: If the pickle file does not exist.
        EOFError: If the pickle file is corrupted or empty.
        
    Example:
        >>> model = load_pickle('models/kmeans_model.pkl')
    """
    import joblib
    return joblib.load(path)


def save_pickle(obj: Any, path: str) -> None:
    """
    Serialize and save a Python object to a pickle file using joblib.
    
    Automatically creates parent directories if they don't exist.
    Joblib is used for efficient serialization of numpy arrays and
    scikit-learn estimators.
    
    Args:
        obj (Any): The Python object to serialize.
        path (str): The target file path for the pickle file.
        
    Returns:
        None
        
    Example:
        >>> save_pickle(model, 'models/kmeans_model.pkl')
        # Saves model and creates models/ directory if needed
    """
    import joblib
    ensure_directory(os.path.dirname(path))
    joblib.dump(obj, path)


def format_currency(value: float, currency: str = "$") -> str:
    """
    Format a numeric value as a currency string.
    
    Args:
        value (float): The numeric value to format.
        currency (str): The currency symbol prefix (default: "$").
        
    Returns:
        str: Formatted currency string with thousand separators and 2 decimal places.
        
    Example:
        >>> format_currency(1234.5)
        '$1,234.50'
        >>> format_currency(999.999, currency='€')
        '€1,000.00'
    """
    return f"{currency}{value:,.2f}"

