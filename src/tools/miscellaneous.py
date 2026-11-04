import numpy as np
import os
import warnings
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

    # Determine the order of magnitude of the uncertainty
    order_of_magnitude = int(np.floor(np.log10(abs(uncertainty))))
    # Round the uncertainty to the specified number of significant figures
    rounded_uncertainty = round(uncertainty, -order_of_magnitude + (significant_figures - 1))
    # Round the value to match the decimal place of the uncertainty
    rounded_value = round(value, -order_of_magnitude + (significant_figures - 1))

    if rounded_value % 1 == 0:
        rounded_value = int(rounded_value)
    if rounded_uncertainty % 1 == 0:
        rounded_uncertainty = int(rounded_uncertainty)

    return f"{rounded_value} ± {rounded_uncertainty}"
