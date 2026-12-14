"""Notebook-controlled presentation limits for the separate pure-gauge analysis."""
import re


def _plain(label):
    return re.sub(r'\\(?:mathrm|mathit|mathbf|rm)|[\s{}_$^\\]', '', label)


def apply_limits(fig, limits=None, *, figure_name=None):
    """Apply group settings and optional exact-filename overrides; never change data."""
    limits = limits or {}
    overrides = limits.get('figures', {}).get(figure_name, {})
    for index, ax in enumerate(fig.axes):
        x, y = _plain(ax.get_xlabel()), _plain(ax.get_ylabel())
        if 'Residual' in y or 'residual' in y:
            group = 'interpolation_residual'
        elif 'beta' in y and y.startswith('1/'):
            group = 'lambda_integrand'
        elif 'Lambda' in y:
            group = 'lambda_parameter'
        elif 'beta' in y:
            ratio = '/' in y and 'g' in y and '4' in y
            if 'a2/t' in x:
                group='continuum_beta_over_g4_vs_a2_over_t' if ratio else 'continuum_beta_vs_a2_over_t'
            else:
                group = ('beta_over_g4_vs_g2' if ratio else 'beta_vs_g2') if 'g' in x and '2' in x else (
                    'infinite_volume_beta_over_g4' if ratio else 'infinite_volume_beta')
        elif 'g' in y and '2' in y and ('V' in x or 'L' in x):
            group = 'infinite_volume_g2'
        else:
            group = None
        settings = dict(limits.get(group, {})) if group else {}
        settings.update({k:v for k,v in overrides.items() if k in ('xlim','ylim')})
        settings.update(overrides.get('axes', {}).get(index, {}))
        for coordinate in ('x','y'):
            bounds = settings.get(f'{coordinate}lim')
            if bounds is not None:
                if len(bounds) != 2:
                    raise ValueError(f'{coordinate}lim must have two bounds or be None')
                getattr(ax, f'set_{coordinate}lim')(*bounds)
    return fig
