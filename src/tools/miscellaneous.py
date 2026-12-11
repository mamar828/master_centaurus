import numpy as np
import os
import warnings
import math
from decimal import Decimal, ROUND_HALF_UP
from contextlib import redirect_stdout
from pdf2image import convert_from_path


def silence_function(func):
    """
    Decorates verbose functions to silence their terminal output.

    Example
    -------
    Silence a noisy polyfit call:
    >>> silence_function(lambda: np.polyfit(x, y, 1))()
    """
    def inner_func(*args, **kwargs):
        with open(os.devnull, "w") as outer_space, redirect_stdout(outer_space), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return func(*args, **kwargs)

    return inner_func

def get_pdf_image_as_array(filename: str, page_number: int = 0, dpi: int = 300) -> np.ndarray:
    """
    Gives a numpy array representation of a specific page from a PDF file.

    Parameters
    ----------
    filename : str
        Path to the PDF file.
    page_number : int, default=0
        Page number to convert (0-indexed).
    dpi : int, default=300
        Resolution for the conversion, in dots per inch.

    Returns
    -------
    np.ndarray
        Numpy array representation of the specified PDF page.
    """
    pages = convert_from_path(filename, dpi=dpi)
    image = np.array(pages[page_number])
    return image

def normalize_0_1(array: np.ndarray) -> np.ndarray:
    """
    Normalizes a numpy array to the range [0, 1], ignoring NaN values.
    """
    return (array - np.nanmin(array)) / (np.nanmax(array) - np.nanmin(array))

def format_uncertainty(value: float, uncertainty: float, significant_figures: int = 1) -> str:
    """
    Formats a value and its uncertainty in the form "value ± uncertainty" with a specified number of significant figures
    for the uncertainty. The value is rounded to match the decimal place of the uncertainty.

    Parameters
    ----------
    value : float
        The central value.
    uncertainty : float
        The uncertainty associated with the value.
    significant_figures : int, default=1
        The number of significant figures to display for the uncertainty.

    Returns
    -------
    str
        A string representation of the value and its uncertainty using the "±" character.
    """
    if uncertainty == 0:
        return f"{value} ± 0"
    if uncertainty < 0:
        raise ValueError("Uncertainty must be non-negative.")
    if significant_figures < 1:
        raise ValueError("Significant figures must be at least 1.")

    # Convert to Decimal via string to avoid binary floating-point artifacts
    d_val = Decimal(str(value))
    d_err = Decimal(str(uncertainty))

    # Find the magnitude of the most significant digit of the uncertainty
    # Example: 0.0456 -> floor(log10(0.0456)) = -2
    magnitude = math.floor(math.log10(abs(uncertainty)))

    # Calculate the decimal place to round to
    # Example: significant_figures=2, magnitude=-2 -> round to 10^(-2 - 2 + 1) = 10^-3
    decimal_places = -(magnitude - significant_figures + 1)
    quantizer = Decimal(f"1e{-decimal_places}")

    # Round both uncertainty and value to the exact same decimal place
    rounded_err = d_err.quantize(quantizer, rounding=ROUND_HALF_UP)
    rounded_val = d_val.quantize(quantizer, rounding=ROUND_HALF_UP)

    # Use fixed-point formatting if decimal_places >= 0, otherwise format as integer
    if decimal_places > 0:
        fmt = f"{{:.{decimal_places}f}}"
        return f"{fmt.format(rounded_val)} ± {fmt.format(rounded_err)}"
    else:
        return f"{int(rounded_val)} ± {int(rounded_err)}"
