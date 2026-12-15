"""Various ways to plot contents of templates table in my ECSV format"""

from itertools import cycle
from warnings import warn
from pathlib import Path

from astropy.table import Table

DEFAULT_COLORS = ["c", "m", "grey"]


def plot_all_templates(
    ax,
    templates_table,
    keys=None,
    with_label=False,
    prefix_label=None,
    color_cycle=None,
    **kwargs,
):
    """Plot all given templates in the same axes.

    ax : axes

    template_table : Table with 'wavelength' and 'flux_<key>' columns

    keys : list of str
      Which templates to plot. By default (None), all templates will be
      plot.

    with_label : bool
      Add the templates to the legend

    prefix_label : prefix for the label in the legend

    color_cycle : list of matplotlib colors

    kwargs : anything that can be passed to axes.plot

    """
    t = templates_table

    flux_keys = list(filter(lambda x: "flux" in x, t.colnames))
    if keys is not None:
        flux_keys = list(filter(lambda x: x.replace("flux_", "") in keys, flux_keys))

    if len(flux_keys) == 0:
        warn(
            f"None of flux keys {keys} are in flux columns {flux_keys} of templates table."
        )

    if color_cycle is not None:
        colors_used = color_cycle
    elif "color" in kwargs:
        colors_used = [kwargs["color"]]
    else:
        colors_used = DEFAULT_COLORS

    for c, flux_key in zip(cycle(colors_used), flux_keys):
        if with_label:
            label = "" if prefix_label is None else prefix_label + "_"
            label += flux_key.replace("flux_", "")
        else:
            label = None

        ax.plot(t["wavelength"], t[flux_key], label=label, **dict(kwargs, color=c))


def default_plot_template_merged(ax, templates_table, keys=None, prefix_label=None):
    """plot the full templates in color"""
    plot_all_templates(
        ax,
        templates_table,
        keys=keys,
        with_label=True,
        prefix_label=prefix_label,
        alpha=0.8,
    )


def default_plot_template_segments(ax, template_segment_tables, keys=None):
    """plot the individual segments in grey"""
    for t in template_segment_tables:
        plot_all_templates(ax, t, keys, with_label=False, alpha=0.25, color="k")


def ensure_templates_table(t):
    """
    Load table if t is path, return t if t is table.

    Parameters
    ----------
    t : astropy Table, or path/string of ecsv table file.

    Returns
    -------

    astropy Table if successful, None if incompatible
    """
    if isinstance(t, Table):
        return t
    elif isinstance(t, (str, Path)):
        return Table.read(t)
    else:
        raise Exception("This is not a templates table")


class TemplateData:
    """Now just copied it to make the plotting code work. But would be
    nice to have it under the `load` module or something."""

    def __init__(self, t_merged, t_segment_list=None):
        """t_merged: path to templates table or table already loaded

        t_segment_list: list of such paths or tables"""
        self.t = ensure_templates_table(t_merged)
        if t_segment_list is not None:
            self.ts_segments = [ensure_templates_table(x) for x in t_segment_list]
        else:
            self.ts_segments = None

    @staticmethod
    def read(fn_table, with_segments=False) -> "TemplateData":
        """Read templates table from file name.

        Automatically determine file name for segment files if with_segments is True"""
        if with_segments:
            path = Path(fn_table)
            pattern = path.name.replace(".ecsv", "_segment*.ecsv")
            segments = list(path.parent.glob(pattern))
        else:
            segments = None

        return TemplateData(fn_table, segments)

    def has_segments(self):
        return self.ts_segments is not None

    def default_plot(self, ax, keys=None, prefix_label=None):
        default_plot_template_merged(ax, self.t, keys, prefix_label)
        if self.ts_segments is not None:
            default_plot_template_segments(ax, self.ts_segments, keys)

    def wavelength_value(self):
        return self.t["wavelength"].value

    def flux_value(self, k):
        return self.t[f"flux_{k}"].value

    def names(self):
        return [s.split("_")[1] for s in self.t.colnames if "flux" in s]
