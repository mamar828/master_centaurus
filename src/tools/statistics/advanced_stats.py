import numpy as np
import warnings
import graphinglib as gl
import emcee
from scipy.optimize import curve_fit, differential_evolution
from copy import deepcopy
from uncertainties import ufloat

from src.tools.miscellaneous import silence_function
from src.tools.statistics.stats_library.build.stats_library import str_func_cpp


np_sort = lambda arr: arr[np.argsort(arr[:,0])]

def structure_function(
    data: np.ndarray,
    order: int,
    log_bin_width: float = None,
    bin_start: float = None,
) -> np.ndarray:
    """
    Computes the structure function of a 2D array.

    Parameters
    ----------
    data : np.ndarray
        Data from which to compute the structure function.
    order : int
        Order of the structure function to compute. This corresponds to the exponent applied on the pair differences.
    log_bin_width : float, optional
        Width of the logarithmic bins for regrouping distances, in logspace. If set to None, 0 or negative, no
        logarithmic binning is applied.
    bin_start : float, optional
        Starting point for the logarithmic bins. This is the lower bound of the first bin. If set to None, 0 or
        negative, no logarithmic binning is applied.

    Returns
    -------
    np.ndarray
        Two-dimensional array with every group of three elements representing the lag and its corresponding structure
        function and uncertainty. The returned array is sorted according to the lag value.
    """
    return np_sort(np.array(str_func_cpp(
        deepcopy(data),
        order,
        log_bin_width if log_bin_width is not None else 0.,
        bin_start if bin_start is not None else 0.,
    )))

def get_fitted_structure_function_figure(
    data: np.ndarray,
    fit_bounds: tuple[float, float],
    number_of_iterations: int = 1000,
) -> gl.SmartFigure:
    """
    Gives the figure of a fitted structure function in the given interval, computing the fit using Monte-Carlo
    uncertainties.

    Parameters
    ----------
    data : np.ndarray
        Data from which to compute the structure function. This should be the data outputted by the function
        `structure_function`.
    fit_bounds : tuple[float, float]
        x interval within which to execute the linear fit. General consensus is that the fit should be done from the
        smallest resolvable scale (e.g. PSF) to half the size of the window within which the structure function is
        computed (e.g. the radius of the circular window).
    number_of_iterations : int, default=1000
        Number of Monte-Carlo iterations to compute the fit uncertainty.

    Returns
    -------
    gl.SmartFigure
        A log-log Figure containing the data points and their uncertainty as well as a linear fit in the given bounds
        with its corresponding fitted slope.
    """
    scatter = gl.Scatter(
        data[:, 0],
        data[:, 1],
        marker_size=3,
        face_color="black",
    )
    scatter.add_errorbars(
        y_error=data[:, 2],
        cap_width=0,
        errorbars_line_width=0.25,
    )

    try:
        # Fit and its uncertainty
        m = (fit_bounds[0] < data[:, 0]) & (data[:, 0] < fit_bounds[1])  # generate the fit mask
        x_values_fit = data[m, 0]
        y_values_distributions = np.random.normal(loc=data[m, 1], scale=data[m, 2], size=(number_of_iterations, np.sum(m)))
        parameters = []
        for y_values_fit in y_values_distributions:
            parameters.append(curve_fit(
                f=lambda x, m, b: b * x**m,
                xdata=x_values_fit,
                ydata=y_values_fit,
                p0=[0.5, 20],
                maxfev=100000
            )[0])

        parameters = np.array(parameters)
        slope = parameters.mean(axis=0)[0]
        slope_uncertainty = parameters.std(axis=0)[0]

        amplitude = curve_fit(
            f=lambda x, b: b * x**slope,
            xdata=x_values_fit,
            ydata=y_values_fit,
            p0=[20],
            maxfev=100000
        )[0]

        fit = gl.Curve.from_function(
            lambda x: amplitude * x**slope,
            *fit_bounds,
            color="red",
            label=f"Slope: ${f"{ufloat(slope, slope_uncertainty):.2u}".replace("+/-", r"\pm")}$",
            line_width=2,
        )

    except Exception as e:
        print(f"Error while fitting the structure function: {e}")
        fit = None

    fig = gl.SmartFigure(elements=[scatter, fit], log_scale_x=True, log_scale_y=True)
    return fig

def piecewise_linear(x: np.ndarray, breakpoint: float, y0: float, m1: float, m2: float) -> np.ndarray:
    """"
    Defines a piecewise linear function with two segments. This is a function that can be used for VSF curve fitting.

    Parameters
    ----------
    x : np.ndarray
        The input values for which to compute the piecewise linear function.
    breakpoint : float
        The x-value at which the function transitions from the first linear segment to the second.
    y0 : float
        The y-value of the function at the breakpoint.
    m1 : float
        The slope of the first linear segment (for x < breakpoint).
    m2 : float
        The slope of the second linear segment (for x >= breakpoint).

    Returns
    -------
    np.ndarray
        The computed y-values of the piecewise linear function corresponding to the input x-values.
    """
    return np.piecewise(
        x,
        [x < breakpoint, x >= breakpoint],
        [lambda x: m1 * (x - breakpoint) + y0, lambda x: m2 * (x - breakpoint) + y0],
    )

def fit_vsf_piecewise(
    data: np.ndarray,
    fit_bounds: tuple[float, float] = None,
    uncertainty_sigma: float = 3.0,
    significantly_different_slopes_sigma: float = 3.0,
    number_of_steps: int = 2000,
    number_of_walkers: int = 32,
    burn_in: int = 500,
    random_seed: int = 0,
    progress: bool = False,
    return_figure: bool = False,
) -> np.ndarray | tuple[np.ndarray, gl.SmartFigure]:
    """
    Fits a velocity structure function (VSF) using a piecewise linear model. This function uses an MCMC sampler to get
    an estimation of the parameter distributions.

    Parameters
    ----------
    data : np.ndarray
        Data from which to compute the VSF parameters. This should be the data outputted by the function
        `structure_function`.
    fit_bounds : tuple[float, float], optional
        x interval within which to fit the model. If omitted, the full data range is used.
    uncertainty_sigma : float, default=3.0
        The number of standard deviations to use when calculating the uncertainties of the fitted parameters. A value of
        1.0 corresponds to a 68% confidence interval (one-sigma), while a value of 3.0 corresponds to a 99.7% confidence
        interval (three-sigma). This calculation assumes that the parameter distributions are Gaussian.
    significantly_different_slopes_sigma : float, default=3.0
        The number of standard deviations to use when determining if the two fitted slopes are significantly different.
        The two slopes are considered significantly different if the absolute difference between them is greater than
        this value times the combined one-sigma uncertainty of the two slopes. If the slopes are not significantly
        different, the fit is done with a single slope instead of two, and the breakpoint corresponds to the
        zero-intercept of the fitted line.
    number_of_steps : int, default=1000
        Number of production MCMC steps, per walker. This excludes the burn-in steps.
    number_of_walkers : int, default=32
        Number of walkers used by the MCMC sampler.
    burn_in : int, default=500
        Number of burn-in steps discarded before calculating the parameter estimates.
    random_seed : int, default=0
        Seed used to initialize the walkers and the MCMC sampler.
    progress : bool, default=False
        Whether to display emcee's progress bar.
    return_figure : bool, default=False
        Whether to return a log-log figure together with the fitted parameters.

    Returns
    -------
    np.ndarray | tuple[np.ndarray, gl.SmartFigure]
        If `return_figure` is False, returns a two-dimensional array containing the maximum-posterior estimate and
        standard deviation (uncertainty) of the fitted parameters. The first axis corresponds to the parameters (i.e.
        breakpoint, y0, m1 and m2 from the `piecewise_linear` function) and the second axis corresponds to the value
        and uncertainty (one-sigma) of each parameter. Note that the breakpoint and y0 parameters are in linear space,
        while m1 and m2 are in log space.
        If `return_figure` is True, returns a tuple containing the fitted parameters and a log-log figure of the VSF as
        a Scatter with the fitted piecewise linear model overlaid as a Curve.
    """
    if data.ndim != 2 or data.shape[1] < 3:
        raise ValueError("data must be a two-dimensional array with at least three columns")
    if number_of_steps <= 0 or burn_in < 0:
        raise ValueError("number_of_steps must be positive and burn_in must be non-negative")
    if number_of_walkers < 8:
        raise ValueError("number_of_walkers must be at least 8 for this four-parameter model")

    if fit_bounds is None:
        fit_bounds = (np.min(data[:, 0]), np.max(data[:, 0]))
    if fit_bounds[0] >= fit_bounds[1]:
        raise ValueError("fit_bounds must be in increasing order")

    m = (fit_bounds[0] <= data[:, 0]) & (data[:, 0] <= fit_bounds[1])
    if np.sum(m) < 4:
        raise ValueError("fit_bounds must contain at least four data points")
    if np.any(~np.isfinite(data[m, :3])) or np.any(data[m, :3] <= 0):
        raise ValueError("fitted distances, VSF values, and uncertainties must be finite and positive")

    x_data = np.log10(data[m, 0])
    y_data = np.log10(data[m, 1])
    y_uncertainty = data[m, 2] / (data[m, 1] * np.log(10))  # uncertainty propagation for y_data = log10(y)

    x_range = x_data.max() - x_data.min()
    y_range = y_data.max() - y_data.min()
    parameter_bounds = np.array([
        [x_data.min() + 0.05 * x_range, x_data.max() - 0.05 * x_range],
        [y_data.min() + 0.05 * y_range, y_data.max() - 0.05 * y_range],
        [0, 2],
        [0, 2],
    ])

    def negative_log_likelihood(parameters: np.ndarray) -> float:
        residuals = (y_data - piecewise_linear(x_data, *parameters)) / y_uncertainty
        return 0.5 * np.sum(residuals**2 + np.log(2 * np.pi * y_uncertainty**2))  # based on gaussian prob. density

    def log_probability(parameters: np.ndarray) -> float:
        if np.any(parameters < parameter_bounds[:, 0]) or np.any(parameters > parameter_bounds[:, 1]):
            return -np.inf
        return -negative_log_likelihood(parameters)

    optimization_result = differential_evolution(
        negative_log_likelihood,
        bounds=parameter_bounds,
        seed=random_seed,
        polish=True,
    )
    initial_parameters = optimization_result.x

    rng = np.random.default_rng(random_seed)
    initial_state = initial_parameters + 1e-1 * rng.normal(
        size=(number_of_walkers, parameter_bounds.shape[0]),
    )
    sampler = emcee.EnsembleSampler(number_of_walkers, parameter_bounds.shape[0], log_probability)
    if random_seed is not None:
        sampler.random_state = np.random.RandomState(random_seed).get_state()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sampler.run_mcmc(initial_state, burn_in + number_of_steps, progress=progress)
    samples = sampler.get_chain(discard=burn_in, flat=True)

    # Convert breakpoint coordinates to linear space
    physical_samples = samples.copy()
    physical_samples[:, 0] = 10 ** samples[:, 0]  # breakpoint
    physical_samples[:, 1] = 10 ** samples[:, 1]  # y0
    lower, median, upper = np.percentile(physical_samples, [16, 50, 84], axis=0)  # one sigma confidence interval
    stacked_parameters = np.column_stack([median, upper - median, median - lower])

    # Symmetrize uncertainties
    stacked_parameters[:, 1] = 0.5 * (stacked_parameters[:, 1] + stacked_parameters[:, 2])
    stacked_parameters = stacked_parameters[:, :2]
    stacked_parameters_save = stacked_parameters * np.array([1, uncertainty_sigma])

    # Check if the two slopes are significantly different
    slope_difference = np.abs(stacked_parameters[2, 0] - stacked_parameters[3, 0])
    combined_uncertainty = np.sqrt(stacked_parameters[2, 1]**2 + stacked_parameters[3, 1]**2)
    if slope_difference < significantly_different_slopes_sigma * combined_uncertainty:
        # If not significantly different, refit with a single slope
        def piecewise_linear_single_slope(x: np.ndarray, breakpoint: float, y0: float, m: float) -> np.ndarray:
            return piecewise_linear(x, breakpoint, y0, m, m)

        def negative_log_likelihood_single_slope(parameters: np.ndarray) -> float:
            residuals = (y_data - piecewise_linear_single_slope(x_data, *parameters)) / y_uncertainty
            return 0.5 * np.sum(residuals**2 + np.log(2 * np.pi * y_uncertainty**2))

        def log_probability_single_slope(parameters: np.ndarray) -> float:
            if np.any(parameters < parameter_bounds[:3, 0]) or np.any(parameters > parameter_bounds[:3, 1]):
                return -np.inf
            return -negative_log_likelihood_single_slope(parameters)

        optimization_result = differential_evolution(
            negative_log_likelihood_single_slope,
            bounds=parameter_bounds[:3],
            seed=random_seed,
            polish=True,
        )
        initial_parameters = optimization_result.x

        initial_state = initial_parameters + 1e-1 * rng.normal(
            size=(number_of_walkers, parameter_bounds[:3].shape[0]),
        )
        sampler = emcee.EnsembleSampler(
            number_of_walkers,
            parameter_bounds[:3].shape[0],
            log_probability_single_slope,
        )
        if random_seed is not None:
            sampler.random_state = np.random.RandomState(random_seed).get_state()

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            sampler.run_mcmc(initial_state, burn_in + number_of_steps, progress=progress)
        samples = sampler.get_chain(discard=burn_in, flat=True)

        physical_samples = samples.copy()
        physical_samples[:, 0] = 10 ** samples[:, 0]  # breakpoint
        physical_samples[:, 1] = 10 ** samples[:, 1]  # y0
        lower, median, upper = np.percentile(physical_samples, [16, 50, 84], axis=0)
        stacked_parameters = np.column_stack([median, upper - median, median - lower])

        stacked_parameters[:, 1] = 0.5 * (stacked_parameters[:, 1] + stacked_parameters[:, 2])
        stacked_parameters = stacked_parameters[:, :2]
        stacked_parameters = np.vstack([stacked_parameters, [np.nan, np.nan]])  # Add a placeholder for the second slope

    # Apply the uncertainty scaling factor
    stacked_parameters[:, 1:] *= uncertainty_sigma

    if return_figure:
        scatter = gl.Scatter(
            data[:, 0],
            data[:, 1],
            marker_size=3,
            face_color="black",
        )
        scatter.add_errorbars(
            y_error=data[:, 2],
            cap_width=0,
            errorbars_line_width=0.25,
        )

        x_predict = np.linspace(x_data.min(), x_data.max(), num=1000)
        median_samples = np.median(samples, axis=0)
        if median_samples.shape[0] == 3:
            median_samples = np.append(median_samples, median_samples[2])
        y_predict = piecewise_linear(x_predict, *median_samples)
        prediction_curve = gl.Curve(
            10**x_predict,
            10**y_predict,
            color="red",
            line_width=2
        )
        fig = gl.SmartFigure(
            log_scale_x=True,
            log_scale_y=True,
            elements=[scatter, prediction_curve],
            annotations=[gl.Text(0.1, 0.9, text=str(stacked_parameters_save), v_align="top", h_align="left", highlight_color="w")],
        )
        return stacked_parameters, fig

    else:
        return stacked_parameters
