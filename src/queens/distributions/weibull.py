#
# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2024-2025, QUEENS contributors.
#
# This file is part of QUEENS.
#
# QUEENS is free software: you can redistribute it and/or modify it under the terms of the GNU
# Lesser General Public License as published by the Free Software Foundation, either version 3 of
# the License, or (at your option) any later version. QUEENS is distributed in the hope that it will
# be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
# FITNESS FOR A PARTICULAR PURPOSE. See the GNU Lesser General Public License for more details. You
# should have received a copy of the GNU Lesser General Public License along with QUEENS. If not,
# see <https://www.gnu.org/licenses/>.
#
"""Weibull Distribution."""

import numpy as np
import scipy.stats

from queens.distributions._distribution import Continuous
from queens.utils.logger_settings import log_init_args


class Weibull(Continuous):
    """Weibull distribution.

    A Weibull distribution based on scipy.stats.weibull_min.
    This is commonly used for reliability analysis and lifetime modeling.

    The distribution has three parameters:
    - c (shape parameter): Determines the shape of the distribution
    - loc (location parameter): Shifts the distribution along the x-axis
    - scale (scale parameter): Stretches or compresses the distribution

    Attributes:
        c (float): Shape parameter of the Weibull distribution, must be > 0.
        loc (float): Location parameter (shift), default is 0.
        scale (float): Scale parameter, must be > 0, default is 1.
        scipy_weibull (scipy.stats.rv_continuous): Scipy Weibull distribution object.
    """

    @log_init_args
    def __init__(self, c, loc=0.0, scale=1.0):
        """Initialize Weibull distribution.

        Args:
            c (float): Shape parameter of the Weibull distribution, must be > 0.
            loc (float): Location parameter (shift), default is 0.
            scale (float): Scale parameter, must be > 0, default is 1.
        """
        c = np.array(c)
        loc = np.array(loc)
        scale = np.array(scale)

        super().check_positivity(c=c, scale=scale)

        scipy_weibull = scipy.stats.weibull_min(c=c, loc=loc, scale=scale)
        mean = scipy_weibull.mean()
        covariance = scipy_weibull.var()

        self.c = c
        self.loc = loc
        self.scale = scale
        self.scipy_weibull = scipy_weibull

        super().__init__(mean=mean, covariance=covariance, dimension=1)

    def cdf(self, x):
        """Cumulative distribution function.

        Args:
            x (np.ndarray): Positions at which the *cdf* is evaluated

        Returns:
            cdf (np.ndarray): CDF at evaluated positions
        """
        cdf = self.scipy_weibull.cdf(x).reshape(-1)
        return cdf

    def draw(self, num_draws=1):
        """Draw samples.

        Args:
            num_draws (int, optional): Number of draws

        Returns:
            samples (np.ndarray): drawn samples from the distribution
        """
        samples = self.scipy_weibull.rvs(size=num_draws).reshape(-1, 1)
        return samples

    def logpdf(self, x):
        """Log of the probability density function.

        Args:
            x (np.ndarray): Positions at which the log pdf is evaluated

        Returns:
            logpdf (np.ndarray): log pdf at evaluated positions
        """
        logpdf = self.scipy_weibull.logpdf(x).reshape(-1)
        return logpdf

    def grad_logpdf(self, x):
        """Gradient of the log pdf with respect to *x*.

        Args:
            x (np.ndarray): Positions at which the gradient of log pdf is evaluated
        """
        raise NotImplementedError(
            "This method is currently not implemented for the Weibull distribution."
        )

    def pdf(self, x):
        """Probability density function.

        Args:
            x (np.ndarray): Positions at which the pdf is evaluated

        Returns:
            pdf (np.ndarray): Pdf at evaluated positions
        """
        pdf = self.scipy_weibull.pdf(x).reshape(-1)
        return pdf

    def ppf(self, quantiles):
        """Percent point function (inverse of cdf — quantiles).

        Args:
            quantiles (np.ndarray): Quantiles at which the ppf is evaluated

        Returns:
            ppf (np.ndarray): Positions which correspond to given quantiles
        """
        ppf = self.scipy_weibull.ppf(quantiles).reshape(-1)
        return ppf
