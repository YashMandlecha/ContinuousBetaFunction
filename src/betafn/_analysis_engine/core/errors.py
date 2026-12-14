"""Errors shared by the toolkit's public configuration interfaces."""


class ConfigurationError(ValueError):
    """Raised when an analysis configuration cannot describe a valid run."""


class PlottingError(ValueError):
    """Raised when selected processed estimates cannot describe a valid plot."""
