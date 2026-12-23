"""Interactive pixel-to-pixel comparison of images with the same shape.

Meant for comparing different reductions of the same data. Works for both sky
images and detector images, since only the pixel grid matters (no WCS needed).

Top row: the images. Bottom row: difference of each image with respect to the
first one. Zoom, pan, and color limits are shared within each row (zoom and pan
also between the rows).

- Hover over a pixel to highlight it, and show its value, in every panel.
- Drag a rectangle in any panel to show only those pixels in the correlation
  plot. Click to go back to using all pixels.
- Use the buttons to choose which two images are shown in the correlation plot.
- Pan or zoom on a color bar (using the matplotlib toolbar) to change the color
  limits for the whole row.

Command line:

    python -m myastro.scripts.image_reduction_comparison a.fits b.fits --stretch sqrt

Python:

    from myastro.scripts.image_reduction_comparison import ImageComparison
    ImageComparison([image_a, image_b], labels=["a", "b"], stretch=np.arcsinh)
    plt.show()

"""

import textwrap
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import LogNorm, Normalize
from matplotlib.patches import Rectangle
from matplotlib.widgets import RadioButtons

from myastro import load

# Options for the command line. The python interface accepts any function.
STRETCHES = {"linear": None, "sqrt": np.sqrt, "log": np.log10}

# Use individual points in the correlation plot below this number of pixels,
# and a 2D histogram above it.
MAX_SCATTER = 5000


class ImageComparison:
    """Figure comparing 2 or more images. See module docstring for usage.

    Parameters
    ----------
    images: list of 2D arrays with the same shape

    labels: list of str, used as titles

    stretch: monotonically increasing function, applied to the pixel values
        before mapping them to colors, e.g. np.sqrt. Needs to work on arrays.
        Pixels where the result is not finite are shown in gray. Only affects
        the colors of the top row: the color bar ticks, tooltips, differences,
        and correlation plot all use the original values.

    Attributes
    ----------
    fig: the matplotlib figure

    image_norm, diff_norm: the color normalization shared by each row. The
        limits of image_norm (vmin, vmax) are in stretched units.

    """

    def __init__(self, images, labels=None, stretch=None):
        # Floats, because differences of unsigned integers (raw detector data)
        # would wrap around.
        self.images = [np.asarray(im, dtype=float) for im in images]
        shapes = [im.shape for im in self.images]
        assert len(shapes) >= 2, "Need at least 2 images"
        assert len(set(shapes)) == 1, f"Images have different shapes: {shapes}"

        if labels is None:
            labels = [f"image {i + 1}" for i in range(len(images))]
        self.labels = labels

        self.region = None  # selected pixels, as (y slice, x slice)
        self._pressed = False
        self._drag_ax = None  # panel in which a region is being drawn
        self._drag_start = None
        self._background = None

        self._make_axes()
        self._plot_images(stretch)
        self._plot_differences()
        self._make_overlay()
        self._make_buttons()
        self._plot_correlation()

        for name, callback in {
            "draw_event": self._on_draw,
            "motion_notify_event": self._on_move,
            "button_press_event": self._on_press,
            "button_release_event": self._on_release,
            "figure_leave_event": self._on_move,
        }.items():
            self.fig.canvas.mpl_connect(name, callback)

        # Matplotlib only keeps weak references to the callbacks. This keeps
        # the figure interactive if the user does not store this object.
        self.fig._image_comparison = self

    # Setting up the figure

    def _make_axes(self):
        n = len(self.images)
        ny, nx = self.images[0].shape
        width = min(3.5, 15 / (n + 1))
        height = np.clip(width * ny / nx, 2.5, 4)
        self.fig = plt.figure(
            figsize=(width * (n + 1) + 1, 2 * height + 1), layout="constrained"
        )
        gs = self.fig.add_gridspec(2, n + 1)

        first = self.fig.add_subplot(gs[0, 0])
        share = {"sharex": first, "sharey": first}
        self.image_axes = [first] + [
            self.fig.add_subplot(gs[0, i], **share) for i in range(1, n)
        ]
        self.diff_axes = [self.fig.add_subplot(gs[1, i], **share) for i in range(1, n)]
        self.corr_ax = self.fig.add_subplot(gs[0, n])
        button_gs = gs[1, n].subgridspec(1, 2)
        self.button_axes = [self.fig.add_subplot(button_gs[i]) for i in range(2)]

    def _plot_row(self, axes, arrays, norm, cmap):
        """Because the norm is shared, so are the color limits."""
        cmap = plt.get_cmap(cmap).with_extremes(bad="0.7")
        for ax, array in zip(axes, arrays):
            im = ax.imshow(
                array, norm=norm, cmap=cmap, origin="lower", interpolation="nearest"
            )
        return self.fig.colorbar(im, ax=axes)

    def _plot_images(self, stretch):
        if stretch is None:
            stretched = self.images
        else:
            with np.errstate(all="ignore"):
                stretched = [np.asarray(stretch(im)) for im in self.images]
            stretched = [np.where(np.isfinite(s), s, np.nan) for s in stretched]

        self.image_norm = Normalize(*finite_percentile(stretched, [1, 99]))
        cbar = self._plot_row(self.image_axes, stretched, self.image_norm, "viridis")
        for i, ax in enumerate(self.image_axes):
            ax.set_title(textwrap.fill(f"{i + 1}: {self.labels[i]}", 30), fontsize=9)

        if stretch is not None:
            # Label the color bar with the original values. Interpolating
            # between pixel values avoids needing the inverse of the stretch.
            values = np.concatenate([im.ravel() for im in self.images])
            result = np.concatenate([s.ravel() for s in stretched])
            values = values[np.isfinite(result)]
            if len(values) > 0:
                values = np.quantile(values, np.linspace(0, 1, 2001))
                result = stretch(values)
                cbar.ax.yaxis.set_major_formatter(
                    lambda t, pos: f"{np.interp(t, result, values):.3g}"
                    if result[0] <= t <= result[-1]
                    else ""
                )

    def _plot_differences(self):
        self.diffs = [im - self.images[0] for im in self.images[1:]]
        (limit,) = finite_percentile([np.abs(d) for d in self.diffs], [99])
        limit = limit if limit > 0 else 1
        self.diff_norm = Normalize(-limit, limit)
        self._plot_row(self.diff_axes, self.diffs, self.diff_norm, "RdBu_r")
        for i, ax in enumerate(self.diff_axes):
            ax.set_title(f"{i + 2} \N{MINUS SIGN} 1", fontsize=9)

    def _make_buttons(self):
        numbers = [str(i + 1) for i in range(len(self.images))]
        self.buttons = []
        for ax, name, active in zip(self.button_axes, "xy", (0, 1)):
            ax.set_title(f"{name} axis", fontsize=9)
            ax.set_box_aspect(1)
            b = RadioButtons(ax, numbers, active=active, useblit=False)
            b.drawon = False  # _plot_correlation already redraws
            b.on_clicked(lambda _: self._plot_correlation())
            self.buttons.append(b)

    def _make_overlay(self):
        """Artists that change while moving the mouse.

        They are animated, i.e. not part of the normal drawing. Instead, they
        are drawn on top of a stored picture of the figure (see
        _draw_overlay), as redrawing all the images would be too slow.
        """
        self.panels = dict(
            zip(self.image_axes + self.diff_axes, self.images + self.diffs)
        )
        self._pixel_artists = {}
        self._region_artists = {}
        for ax in self.panels:
            style = dict(fill=False, animated=True, visible=False)
            outline = ax.add_patch(Rectangle((0, 0), 1, 1, ec="red", **style))
            # fixed size on screen, for when the pixels are tiny
            (marker,) = ax.plot(
                [], [], "o", ms=10, mfc="none", mec="red", animated=True, visible=False
            )
            tooltip = ax.annotate(
                "",
                (0, 0),
                xytext=(10, 10),
                textcoords="offset points",
                fontsize=8,
                bbox=dict(boxstyle="round", fc="white", ec="0.5", alpha=0.9),
                animated=True,
                visible=False,
            )
            self._pixel_artists[ax] = (outline, marker, tooltip)
            self._region_artists[ax] = ax.add_patch(
                Rectangle((0, 0), 1, 1, ec="magenta", lw=1.5, **style)
            )

    # Correlation plot

    def _plot_correlation(self):
        ix, iy = (b.index_selected for b in self.buttons)
        region = (slice(None), slice(None)) if self.region is None else self.region
        x = self.images[ix][region].ravel()
        y = self.images[iy][region].ravel()
        good = np.isfinite(x) & np.isfinite(y)
        x, y = x[good], y[good]

        ax = self.corr_ax
        ax.clear()
        ax.set_box_aspect(1)
        ax.set_xlabel(f"image {ix + 1}")
        ax.set_ylabel(f"image {iy + 1}")
        title = f"{'all' if self.region is None else 'selected'} pixels, N = {len(x)}"

        if len(x) > 0:
            # Same range for x and y. Outliers would ruin the histogram bins.
            percentiles = [0, 100] if len(x) <= MAX_SCATTER else [0.1, 99.9]
            lo, hi = finite_percentile([x, y], percentiles)
            pad = 0.03 * (hi - lo) if hi > lo else 0.5
            lo, hi = lo - pad, hi + pad
            if len(x) <= MAX_SCATTER:
                ax.plot(x, y, ".", ms=3, alpha=0.5)
            else:
                ax.hist2d(
                    x, y, bins=150, range=[[lo, hi], [lo, hi]], norm=LogNorm(), cmin=1
                )
            ax.axline((lo, lo), (hi, hi), color="red", lw=0.8, ls="--")
            ax.set(xlim=(lo, hi), ylim=(lo, hi))
            if np.ptp(x) > 0 and np.ptp(y) > 0:
                title += f"\nPearson r = {np.corrcoef(x, y)[0, 1]:.4f}"
        ax.set_title(title, fontsize=9)

        # Shows the pixel under the mouse. Recreated because of ax.clear().
        (self._corr_marker,) = ax.plot(
            [], [], "o", ms=8, mfc="none", mec="red", animated=True, visible=False
        )
        self.fig.canvas.draw_idle()

    def select_region(self, region):
        """Choose which pixels to use for the correlation plot.

        region: tuple (y slice, x slice), or None to use all pixels

        """
        self.region = region
        self._show_region(region)
        self._plot_correlation()

    # Overlay and mouse events

    def _show_region(self, region):
        for rect in self._region_artists.values():
            rect.set_visible(region is not None)
            if region is not None:
                ys, xs = region
                rect.set_bounds(
                    xs.start - 0.5,
                    ys.start - 0.5,
                    xs.stop - xs.start,
                    ys.stop - ys.start,
                )

    def _show_pixel(self, pixel):
        """Highlight pixel (x, y) in all panels, or nothing if None."""
        for artists in self._pixel_artists.values():
            for a in artists:
                a.set_visible(pixel is not None)
        self._corr_marker.set_visible(pixel is not None)
        if pixel is None:
            return

        x, y = pixel
        for ax, (outline, marker, tooltip) in self._pixel_artists.items():
            outline.set_xy((x - 0.5, y - 0.5))
            marker.set_data([x], [y])
            tooltip.xy = (x, y)
            tooltip.set_text(f"({x}, {y})\n{self.panels[ax][y, x]:.5g}")
            # Put the text on the side that has the most space
            fx, fy = ax.transAxes.inverted().transform(ax.transData.transform((x, y)))
            tooltip.set_position((10 if fx < 0.5 else -10, 10 if fy < 0.5 else -10))
            tooltip.set_ha("left" if fx < 0.5 else "right")
            tooltip.set_va("bottom" if fy < 0.5 else "top")

        ix, iy = (b.index_selected for b in self.buttons)
        self._corr_marker.set_data([self.images[ix][y, x]], [self.images[iy][y, x]])

    def _on_draw(self, event):
        canvas = self.fig.canvas
        if canvas.is_saving() or not canvas.supports_blit:
            return
        self._background = canvas.copy_from_bbox(self.fig.bbox)
        self._draw_overlay()

    def _draw_overlay(self):
        if self._background is None:
            return
        canvas = self.fig.canvas
        canvas.restore_region(self._background)
        for rect in self._region_artists.values():
            rect.axes.draw_artist(rect)
        self.corr_ax.draw_artist(self._corr_marker)
        for artists in self._pixel_artists.values():
            for a in artists:
                a.axes.draw_artist(a)
        canvas.blit(self.fig.bbox)

    def _pixel_at(self, ax, event):
        """Pixel (x, y) at the mouse position. Can be outside of the image."""
        x, y = ax.transData.inverted().transform((event.x, event.y))
        return int(np.floor(x + 0.5)), int(np.floor(y + 0.5))

    def _dragged_region(self, event):
        ny, nx = self.images[0].shape
        end = np.clip(self._pixel_at(self._drag_ax, event), 0, (nx - 1, ny - 1))
        (x0, x1), (y0, y1) = (
            sorted((int(a), int(b))) for a, b in zip(self._drag_start, end)
        )
        return slice(y0, y1 + 1), slice(x0, x1 + 1)

    def _on_press(self, event):
        self._pressed = True
        # The lock is active when the zoom or pan tool is selected
        if (
            event.button == 1
            and event.inaxes in self.panels
            and not self.fig.canvas.widgetlock.locked()
        ):
            x, y = self._pixel_at(event.inaxes, event)
            ny, nx = self.images[0].shape
            if 0 <= x < nx and 0 <= y < ny:
                self._drag_ax = event.inaxes
                self._drag_start = (x, y)
                self._show_pixel(None)

    def _on_move(self, event):
        if self._drag_ax is not None:
            self._show_region(self._dragged_region(event))
        elif self._pressed:
            return  # toolbar is zooming or panning
        else:
            pixel = None
            if event.inaxes in self.panels:
                x, y = self._pixel_at(event.inaxes, event)
                ny, nx = self.images[0].shape
                if 0 <= x < nx and 0 <= y < ny:
                    pixel = (x, y)
            self._show_pixel(pixel)
        self._draw_overlay()

    def _on_release(self, event):
        self._pressed = False
        if self._drag_ax is None or event.button != 1:
            return
        region = self._dragged_region(event)
        clicked = self._pixel_at(self._drag_ax, event) == self._drag_start
        self._drag_ax = None
        self.select_region(None if clicked else region)


def finite_percentile(arrays, percentiles):
    """Percentiles of all finite values in a list of arrays combined."""
    values = np.concatenate([a[np.isfinite(a)] for a in arrays])
    if len(values) == 0:
        return np.linspace(0, 1, len(percentiles))
    return np.percentile(values, percentiles)


def main():
    ap = ArgumentParser(description="Compare 2 to 4 images of the same shape.")
    ap.add_argument("files", nargs="+", help="fits files")
    ap.add_argument(
        "-e", "--ext", help="extension name or index (default: SCI or first image)"
    )
    ap.add_argument("-l", "--labels", nargs="+", help="one label per file")
    ap.add_argument("-s", "--stretch", choices=STRETCHES, default="linear")
    args = ap.parse_args()
    if not 2 <= len(args.files) <= 4:
        ap.error("need 2 to 4 files")
    if args.labels is not None and len(args.labels) != len(args.files):
        ap.error("need one label per file")

    ext = int(args.ext) if args.ext and args.ext.isdigit() else args.ext
    images = [load.fits_image(f, ext)[0] for f in args.files]

    labels = args.labels
    if labels is None:
        labels = [Path(f).name for f in args.files]
        if len(set(labels)) < len(labels):
            # same file name in different directories
            labels = args.files

    ImageComparison(images, labels, STRETCHES[args.stretch])
    plt.show()


if __name__ == "__main__":
    main()
