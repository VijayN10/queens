"""
Scipy-based LogNormal distribution wrapper for Queens.

This wrapper allows using scipy's lognorm distribution directly,
which supports the 3-parameter form: lognorm(s, loc, scale).
This is needed because fitted distributions may have non-zero loc parameters.
"""

import numpy as np
import scipy.stats

from queens.distributions._distribution import Continuous
from queens.utils.logger_settings import log_init_args


class ScipyLogNormal(Continuous):
    """LogNormal distribution using scipy.stats.lognorm.

    This is a wrapper around scipy.stats.lognorm that provides
    the Queens distribution interface. It supports the full
    3-parameter form with location shift.

    Parameterization:
        Y ~ lognorm(s, loc, scale)
        where Y = loc + scale * exp(X) and X ~ Normal(0, s^2)

    Attributes:
        s (float): Shape parameter (standard deviation of underlying normal).
        loc (float): Location parameter (shift).
        scale (float): Scale parameter.
        scipy_lognorm (scipy.stats.rv_continuous): Scipy lognorm distribution object.
    """

    @log_init_args
    def __init__(self, s, loc=0.0, scale=1.0):
        """Initialize ScipyLogNormal distribution.

        Args:
            s (float): Shape parameter, must be > 0.
            loc (float): Location parameter (shift), default is 0.
            scale (float): Scale parameter, must be > 0, default is 1.
        """
        s = np.array(s)
        loc = np.array(loc)
        scale = np.array(scale)

        # Check positivity for s and scale
        if np.any(s <= 0):
            raise ValueError(f"Shape parameter s must be > 0, got {s}")
        if np.any(scale <= 0):
            raise ValueError(f"Scale parameter must be > 0, got {scale}")

        scipy_lognorm = scipy.stats.lognorm(s=s, loc=loc, scale=scale)
        mean = scipy_lognorm.mean()
        covariance = scipy_lognorm.var()

        self.s = s
        self.loc = loc
        self.scale = scale
        self.scipy_lognorm = scipy_lognorm

        super().__init__(mean=mean, covariance=covariance, dimension=1)

    def cdf(self, x):
        """Cumulative distribution function.

        Args:
            x (np.ndarray): Positions at which the *cdf* is evaluated

        Returns:
            cdf (np.ndarray): CDF at evaluated positions
        """
        cdf = self.scipy_lognorm.cdf(x).reshape(-1)
        return cdf

    def draw(self, num_draws=1):
        """Draw samples.

        Args:
            num_draws (int, optional): Number of draws

        Returns:
            samples (np.ndarray): drawn samples from the distribution
        """
        samples = self.scipy_lognorm.rvs(size=num_draws).reshape(-1, 1)
        return samples

    def logpdf(self, x):
        """Log of the probability density function.

        Args:
            x (np.ndarray): Positions at which the log pdf is evaluated

        Returns:
            logpdf (np.ndarray): log pdf at evaluated positions
        """
        logpdf = self.scipy_lognorm.logpdf(x).reshape(-1)
        return logpdf

    def grad_logpdf(self, x):
        """Gradient of the log pdf with respect to *x*.

        Args:
            x (np.ndarray): Positions at which the gradient of log pdf is evaluated
        """
        raise NotImplementedError(
            "This method is currently not implemented for the ScipyLogNormal distribution."
        )

    def pdf(self, x):
        """Probability density function.

        Args:
            x (np.ndarray): Positions at which the pdf is evaluated

        Returns:
            pdf (np.ndarray): Pdf at evaluated positions
        """
        pdf = self.scipy_lognorm.pdf(x).reshape(-1)
        return pdf

    def ppf(self, quantiles):
        """Percent point function (inverse of cdf — quantiles).

        Args:
            quantiles (np.ndarray): Quantiles at which the ppf is evaluated

        Returns:
            ppf (np.ndarray): Positions which correspond to given quantiles
        """
        ppf = self.scipy_lognorm.ppf(quantiles).reshape(-1)
        return ppf
