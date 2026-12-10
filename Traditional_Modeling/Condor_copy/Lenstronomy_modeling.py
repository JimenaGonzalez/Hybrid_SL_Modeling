# %% [markdown]
# ## Modeling strong gravitational lenses with Lenstronomy, using as input ML estimates
# 
# Notebook originally developed by Gillian Cartwright [Original notebook](https://github.com/gilliancartwright/Image-Segmentation/blob/main/Model.ipynb)

# %%
script = True
cluster = True

# %%
import random
import time
import corner
import sys
import os
import pandas as pd
import numpy as np

from astropy.io import fits
from astropy.visualization import astropy_mpl_style
from astropy.visualization import make_lupton_rgb
from astropy.table import Table

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.pyplot import axes
plt.style.use(astropy_mpl_style)
import matplotlib as mpl

from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar
import matplotlib.font_manager as fm

mpl.rcParams["font.family"] = "serif"
mpl.rcParams["font.serif"] = ["DejaVu Serif"]
plt.style.use('dark_background')


# %%
# ---- Backend switch ---- Import jaxtronomy if available
USE_JAX = True

if USE_JAX:
    import jax
    jax.config.update("jax_enable_x64", True)  # lens modeling wants 64-bit floats

import importlib

def backend_import(module_path, name):
    """Import `name` from jaxtronomy if USE_JAX (falling back to lenstronomy if not ported)."""
    if USE_JAX:
        try:
            obj = getattr(importlib.import_module(f"jaxtronomy.{module_path}"), name)
            print(f"{name:<16} <- jaxtronomy")
            return obj
        except (ImportError, AttributeError):
            print(f"{name:<16} <- lenstronomy  (not found in jaxtronomy)")
    return getattr(importlib.import_module(f"lenstronomy.{module_path}"), name)

# Computational classes: switch with the flag
ImageData       = backend_import("Data.imaging_data", "ImageData")
PSF             = backend_import("Data.psf", "PSF")
ImageLinearFit  = backend_import("ImSim.image_linear_solve", "ImageLinearFit")
LensModel       = backend_import("LensModel.lens_model", "LensModel")
FittingSequence = backend_import("Workflow.fitting_sequence", "FittingSequence")
LensModelExtensions = backend_import("LensModel.lens_model_extensions", "LensModelExtensions")

# Utilities and plotting: always lenstronomy
from lenstronomy.Util import util
from lenstronomy.Util import mask_util
from lenstronomy.Plots import plot_util
from lenstronomy.Plots.model_plot import ModelPlot


# %%
# Helper functions for plotting with older style limits
HEAT = mpl.colormaps["gist_heat"].with_extremes(bad="k", under="k")

def old_style_limits(modelPlot, i):
    """Colour limits the way older lenstronomy computed them: full log-model range."""
    log_model = np.log10(modelPlot._band_plot_list[i]._model)
    log_model[np.isnan(log_model)] = -5
    return max(np.min(log_model), -5), min(np.max(log_model), 10)

# %%
def seed_everything(seed):
    """
    @author Jimena Gonzalez
    Seeds basic parameters for reproductibility of results
    Args:
        * seed {int}: number of the seed
    Returns: void
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


# %%
def get_data(filename):
    hdu_list = fits.open(filename)
    original = hdu_list[1].data.astype(np.float64)
    segmented = hdu_list[2].data.astype(np.float64)
    data = Table(hdu_list[3].data).to_pandas()
    
    hdu_list.close()
    return original, segmented, data

def get_psfdata(filename, coadd_id):
    data_psf = pd.read_csv(filename)
    row_tmp = data_psf[data_psf['coadd_object_id'] == int(coadd_id)].iloc[0]
    row_dict = row_tmp.to_dict()
    return(row_dict)

# %%
def plot_rgb_image(original, image, coadd_id, title=None):
    """
    Plot 3 channel rgb image
    Args: 
        * image {(3, pix, pix) numpy array}
        * title {str} (optional)
    Returns: void
    """
    fig, ax = plt.subplots(figsize=(4, 3), ncols=2)
    
    rgb = make_lupton_rgb(original[2], original[1], original[0], Q=11., stretch=40.)
    #rgb = np.flipud(rgb)
    ax[0].imshow(rgb, aspect='equal', origin='lower')
    ax[0].axis('off')
    ax[0].set_title('Original')
    
    rgb = make_lupton_rgb(image[2], image[1], image[0], Q=11., stretch=40.)
    #rgb = np.flipud(rgb)
    ax[1].imshow(rgb, aspect='equal', origin='lower')
    ax[1].axis('off')
    ax[1].set_title('Masked')

    #if title is not None:
    #    ax.set_title(title)

    if script:
        plt.savefig(f"{coadd_id}_rgb.pdf", dpi=300, bbox_inches="tight")
    else:
        plt.savefig(f"modeling_data/{coadd_id}_rgb.pdf", dpi=300, bbox_inches="tight")
        plt.show()
    
    plt.close()
        


# %%
#To remove

def save_rgb_image(image, image_name, title=None):
    """
    Plot 3 channel rgb image
    Args: 
        * image {(3, pix, pix) numpy array}
        * title {str} (optional)
    Returns: void
    """
    fig, ax = plt.subplots(figsize=(3, 3))
    rgb = make_lupton_rgb(image[2], image[1], image[0], Q=11., stretch=40.)
    ax.imshow(rgb, aspect='equal', origin='lower')
    ax.axis('off')

    if title is not None:
        ax.set_title(title)
    
    plt.savefig(image_name + '_RGB.png', format='png')
    plt.show()
    plt.close()


# %%
def plot_multiple(images, coadd_id, titles=None):
    """
    Plot multiple images in single row with optional titles
    Args:
        * images {list}: list of 2d numpy arrays of images
        * titles {list} (optional): list of strings, must be same length as images
    """
    fig, ax = plt.subplots(figsize=(3*len(images), len(images)), ncols=len(images))
    
    for i, img in enumerate(images):
        #img = np.flipud(img)
        ax[i].imshow(img, aspect='equal', origin='lower', cmap='magma')
        ax[i].axis('off')

        if titles is not None:
            ax[i].set_title(titles[i])

    if script:
        plt.savefig(f"{coadd_id}_multiple_masks.pdf", dpi=300, bbox_inches="tight")
    else:
        plt.savefig(f"modeling_data/{coadd_id}_multiple_masks.pdf", dpi=300, bbox_inches="tight")
        plt.show()
    plt.close()     

# %%
def blue_rgb(image):
    imager = 0.0005 * image[2]
    imageg = 3 * image[1]
    imageb = 15 * image[0]
    rgb = np.array([imager, imageg, imageb], dtype=np.float32)

    # Make sure values are within [0, 255]
    rgb = np.clip(rgb, 0, 255)
    rgb = rgb.transpose(1, 2, 0)

    # Increase contrast: stretch min..max to 0..255
    min_img, max_img = rgb.min(), rgb.max()
    rgb = (rgb - min_img) / max(max_img - min_img, 1e-6) * 255

    rgb = rgb.astype(np.uint8)
    return rgb
    
def plot_mask(image, complete):
    fig, ax = plt.subplots(figsize=(4, 3), nrows=2, ncols=3)
    
    ax[0, 0].set_title('Normal PNG', fontsize=11)
    rgb = make_lupton_rgb(image[2], image[1], image[0], Q=11., stretch=40.)
    ax[0, 0].imshow(rgb, aspect='equal', origin='lower')
    
    ax[0, 1].set_title('Blue PNG', fontsize=11)
    rgb = blue_rgb(image)
    ax[0, 1].imshow(rgb, aspect='equal', origin='lower')
    
    ax[0, 2].set_title('Complete Mask', fontsize=11)
    ax[0, 2].imshow(complete[0, :, :], interpolation='nearest', cmap='magma', origin='lower')  # source
    ax[0, 2].imshow(complete[1, :, :], alpha=0.5, interpolation='bilinear', cmap='spring', origin='lower')  # lens
    ax[0, 2].imshow(complete[2, :, :], alpha=0.5, interpolation='bilinear', cmap='cool', origin='lower') # noise
    
    ax[1, 0].set_title('Deflector', fontsize=11)
    ax[1, 0].imshow(complete[1, :, :], cmap='magma', origin='lower')
    ax[1, 1].set_title('Source', fontsize=11)
    ax[1, 1].imshow(complete[0, :, :], cmap='magma', origin='lower')
    ax[1, 2].set_title('Noise', fontsize=11)
    ax[1, 2].imshow(complete[2, :, :], cmap='magma', origin='lower')

    for a in ax.flatten():
        a.set_xticks([])
        a.set_yticks([])

        for spine in a.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor('white')
            spine.set_linewidth(1)
    
    plt.tight_layout()
        
    if script:
        plt.savefig(f"{coadd_id}_completeMasks.pdf", dpi=300, bbox_inches="tight")
    else:
        plt.savefig(f"modeling_data/{coadd_id}_completeMasks.pdf", dpi=300, bbox_inches="tight")
        plt.show()
    plt.close() 


# NEW CODE for zooniverse

def _style_axis(a, title=None, spine_color='white'):
    if title:
        a.set_title(title, fontsize=12)
    a.set_xticks([])
    a.set_yticks([])
    for spine in a.spines.values():
        spine.set_visible(True)
        spine.set_edgecolor(spine_color)
        spine.set_linewidth(1)

def _save(fig, suffix, typefile):
    #If typefile = 'pdf' dpi=300
    if script:
        fig.savefig(f"{coadd_id}_{suffix}.{typefile}", bbox_inches="tight", dpi=150) #For journal printing dpi=300
    else:
        fig.savefig(f"modeling_data/{coadd_id}_{suffix}.{typefile}", bbox_inches="tight", dpi=150)
        plt.show()
    plt.close(fig)

def plot_color_image_zoo(image, typefile, title='Color PNG'):
    fig, ax = plt.subplots(figsize=(2, 2))
    rgb = make_lupton_rgb(image[2], image[1], image[0], Q=11., stretch=40.)
    ax.imshow(rgb, aspect='equal', origin='lower')
    _style_axis(ax, title)
    fig.tight_layout()
    _save(fig, "pngNormal", typefile)

def plot_blue_image_zoo(image, typefile, title='Blue PNG'):
    fig, ax = plt.subplots(figsize=(2, 2))
    rgb = blue_rgb(image)
    ax.imshow(rgb, aspect='equal', origin='lower')
    _style_axis(ax, title)
    fig.tight_layout()
    _save(fig, "pngBlue", typefile)

def plot_complete_mask_zoo(complete, typefile, title='Complete Mask', thresh=0.2):
    fig, ax = plt.subplots(figsize=(2, 2))
    ax.set_facecolor('black')

    source = np.ma.masked_less_equal(complete[0], thresh)
    lens   = np.ma.masked_less_equal(complete[1], thresh)
    noise  = np.ma.masked_less_equal(complete[2], thresh)

    ax.imshow(source, cmap=ListedColormap(['darkturquoise']), interpolation='nearest',  origin='lower')
    ax.imshow(lens,   cmap=ListedColormap(['goldenrod']),     interpolation='bilinear', origin='lower')
    ax.imshow(noise,  cmap=ListedColormap(['orchid']),        interpolation='bilinear', origin='lower')

    _style_axis(ax, title)
    fig.tight_layout()
    _save(fig, "mask", typefile)

def plot_all_zoo(image, complete):
    typefile = 'png'
    plot_color_image_zoo(image, typefile)
    plot_blue_image_zoo(image, typefile)
    plot_complete_mask_zoo(complete, typefile)

# %%
def get_stats(values):
    """
    Get mean, stdev, min, and max from list of values
    Args: 
        * values {list}
    Returns: mean, stdev, min, max
    """
    return np.mean(values), np.std(values), np.min(values), np.max(values)


# %%
def normalize(flat):
    """
    Normalize a 1D numpy array between 0-100
    Args:
        * flat {numpy 1D array}: array to be normalized
    Returns: normalized 1D numpy array
    """
    flat.astype(np.float64)
    MIN = np.min(flat)
    MAX = np.max(flat)
    for i in range(len(flat)):
        flat[i] = (flat[i]-MIN)/(MAX-MIN)

    return flat

# %%
# Camera Specifications
EXP_TIME = 90.  # exposure time 
NUM_PIX = 45  # pixels per axis
DELTA_PIX = 0.2637  # pixel size in arcsec

# set seeds
seed_everything(9)

# %%
def get_rms(image, complete_mask, testing=False):
    """
    Randomly select 1/4 of all background pixels to find background RMS
    Args: 
        * image {(3, pix, pix) numpy array}: original rgb image
        * complete_mask {(3, pix, pix) numpy array}:
    Returns: g, r, i RMS values
    """
    # select pixels farthest to the edge
    # get coordinates of the background region from mask
    background_coords = []
    for i in range(len(complete_mask[3, :, 0])):
        for j in range(len(complete_mask[3, 0, :])):
            if complete_mask[3, i, j] > 0.75 and np.sqrt((i-45/2)**2 + (j-45/2)**2) >= 20:  # TESTING
                background_coords.append([i, j])

    g_vals = []
    r_vals = []
    i_vals = []

    if testing:
        where=np.zeros((45, 45))
    # randomly select 1/4 of background for sampling
    for coords in random.sample(background_coords, int(len(background_coords)/4)):
        if testing:
            where[coords[0], coords[1]] = 1

        g_vals.append(image[0, coords[0], coords[1]])
        r_vals.append(image[1, coords[0], coords[1]])
        i_vals.append(image[2, coords[0], coords[1]])

    if testing:
        plt.imshow(where, cmap='gist_gray', origin='lower')
        plt.show()
        plt.close()
    
    rms_list = []  # rms values will be saved here and returned
    for flat_image in [g_vals, r_vals, i_vals]:
        squared_vals = []
        for i in range(len(flat_image)):
            squared_vals.append(flat_image[i]**2)

        rms_list.append(np.sqrt(np.mean(squared_vals)))

    return rms_list[0], rms_list[1], rms_list[2]


# %%
def get_lens_coords(lens_mask):
    """
    Get the coordinates of the brightest lens pixels from segmentation output
    Args:
        * lens_mask {2d numpy array}
    Returns: list of lens ra and dec coords
    """
    # get coordinates of the lens region from mask in ra and dec
    lens_ra = []
    lens_dec = []
    for i in range(NUM_PIX):
        for j in range(NUM_PIX):
            if lens_mask[i][j] >= 0.5:  # select only brightest pixels
                ra = (i - (NUM_PIX)/2) * DELTA_PIX
                dec = (j - (NUM_PIX)/2) * DELTA_PIX
                lens_ra.append(ra)
                lens_dec.append(dec)

    return lens_ra, lens_dec

# %%
def approx_theta_E(center_ra, center_dec, source_mask):
    """
    Approximate the einstein radius and error from source light
    Input: 
        * center_ra {float}: ra coordinate of center of lens in arcsec
        * center_dec {float}: dec coordinate of center of lens in arcsec
        * source_mask {2d numpy array}
    Returns: avg & stdev of distance from source to lens center in arcsec
    """
    d = []
    for i in range(0, NUM_PIX):
        for j in range (0, NUM_PIX):
            if source_mask[i][j] >= 0.5:
                # translate x, y into ra, dec
                ra = (i - (NUM_PIX)/2) * DELTA_PIX
                dec = (j - (NUM_PIX)/2) * DELTA_PIX

                sigma_ra = center_ra - ra
                sigma_dec = center_dec - dec

                dist = np.sqrt(sigma_ra ** 2 + sigma_dec ** 2)
                d.append(dist)

    return np.mean(d), np.std(d)


# %%
def add_mask(band, kwargs_data, kwargs_psf, kwargs_numerics, mask_2d):
    """
    Mask out pixels labeled as 'noise' for single band
    Input:
        * band {2d numpy array}: g, r, or i band image
        * kwargs_data {dict}: data keyword args for g, r, or i band
        * kwargs_psf {dict}: psf keyword args for g, r, or i band
    Returns: void
    """
    # apply mask
    imageData = ImageData(**kwargs_data)
    imagePSF = PSF(**kwargs_psf)
    imageFit = ImageLinearFit(data_class=imageData, 
                              psf_class=imagePSF,
                              kwargs_numerics=kwargs_numerics, 
                              likelihood_mask=mask_2d)

    mask_1d = imageFit.image2array_masked(band)
    masked_image = imageFit.array_masked2image(mask_1d).astype(np.float64)

    # update kwargs_data with masked image
    kwargs_data.update({'image_data': masked_image})
    return kwargs_data, masked_image


# %%
def get_critical_curves_and_caustics(modelPlot, band_index=1, oversample=4):
    """
    Critical curves (image plane) and caustics (source plane) of the best-fit lens model.
    Returns dict with 'crit' and 'caus', each {'arcsec': [(ra, dec), ...], 'pix': [(x, y), ...]}
    ('pix' maps through the data grid, so use it only on image-plane panels).
    """
    bp = modelPlot._band_plot_list[band_index]
    coords = bp._coords                      # ImageData: map_coord2pix, pixel_width, center all exist
    lens_ext = bp._lens_model_ext            # already built by lenstronomy (was bp._lensModel)

    ny, nx = bp._data.shape                  # was bp._image, which doesn't exist in 1.7.1
    print(nx, ny)
    pix = coords.pixel_width
    cx, cy = bp._x_center, bp._y_center      # same as coords.center; replaces the map_pix2coord call

    ra_cr, dec_cr, ra_ca, dec_ca = lens_ext.critical_curve_caustics(
        bp._kwargs_lens_partial,
        compute_window=max(nx, ny) * pix,
        grid_scale=pix / oversample,
        center_x=cx, center_y=cy)

    def pack(ras, decs):
        arcsec = [(np.asarray(r), np.asarray(d)) for r, d in zip(ras, decs)]
        pixel = [tuple(np.asarray(c) for c in coords.map_coord2pix(r, d)) for r, d in arcsec]
        return {'arcsec': arcsec, 'pix': pixel}

    return {'crit': pack(ra_cr, dec_cr), 'caus': pack(ra_ca, dec_ca)}


def draw_curves(ax, curves, color="white", lw=0.8, ls="-", **kw):
    """curves: list of (x, y) arrays. Closes each loop."""
    for x, y in curves:
        ax.plot(np.append(x, x[0]), np.append(y, y[0]), color=color, lw=lw, ls=ls, **kw)


def get_delensed_source(modelPlot, num_pix=100, delta_pix=0.03, center=None):
    """
    Reconstructed source (g, r, i) on a source-plane grid, in the same surface-brightness
    units as the data so the Lupton Q/stretch stay comparable.
    Returns: list of 3 arrays, coords_source (use it to map caustics to this grid)
    """
    bp_ref = modelPlot._band_plot_list[1]
    if center is None:                                   # centre the view on the lens, where the caustics sit
        kl = bp_ref._kwargs_lens_partial[0]
        center = [kl['center_x'], kl['center_y']]

    bands = []
    for i in range(3):
        bp = modelPlot._band_plot_list[i]
        src, coords_src = bp.source(num_pix, delta_pix, center=center)   # source * delta_pix**2
        bands.append(src * (bp._delta_pix / delta_pix) ** 2)             # -> per data-pixel area
    return bands, coords_src

def get_deflector_subtracted(modelPlot, image):
    """
    Observed image minus the fitted deflector (lens) light, for g, r, i.
    Returns: list of 3 arrays (observed - lens light), list of 3 arrays (lens light only)
    """
    sub, lens_light = [], []
    for i in range(3):
        bp = modelPlot._band_plot_list[i]
        ll = bp._bandmodel.lens_surface_brightness(bp._kwargs_lens_light_partial)  # convolved, data grid
        lens_light.append(ll)
        sub.append(image[i] - ll)
    return sub, lens_light

def add_scale_bar(ax, pix_per_arcsec, n_pix, arcsec=1.0, label=None,
                  loc="lower left", color="white", fontsize=9):
    """Scale bar of length `arcsec` on an image panel drawn in pixel coordinates.
    pix_per_arcsec: pixels per arcsec on THIS panel; n_pix: panel width in pixels (sets bar thickness)."""
    label = label if label is not None else f'{arcsec:g}"'
    bar = AnchoredSizeBar(
        ax.transData, arcsec * pix_per_arcsec, label, loc,
        pad=0.6, borderpad=0.4, sep=3,
        color=color, frameon=False,
        size_vertical=0.012 * n_pix,                     # bar thickness ~1% of panel width
        label_top=True,
        fontproperties=fm.FontProperties(size=fontsize))
    ax.add_artist(bar)

# %%



def model_plot_all_bands(modelPlot, coadd_id):
    """
    Plot observed, reconstructed, residual, and magnification plots for rgb image
    Args:
        * modelPlot {ModelPlot class instance}
        * coadd_id {int}: image ID
    Returns: void
    """
    f, axes = plt.subplots(3, 3, figsize=(13, 12))

    # plot observed, reconstructed, residual, and magnification plots
    for i in range(3):
        vmin, vmax = old_style_limits(modelPlot, i)
        common = dict(kwargs_title=None, kwargs_colorbar={"label": ""},
                              kwargs_coordinate_arrows=None)

        modelPlot.data_plot(ax=axes[i][0], band_index=i, cmap=HEAT, vmin=vmin, vmax=vmax, **common)
        modelPlot.model_plot(ax=axes[i][1], band_index=i, image_names=True,
                             cmap=HEAT, vmin=vmin, vmax=vmax, **common)
        modelPlot.normalized_residual_plot(ax=axes[i][2], vmin=-6, vmax=6, band_index=i,
                                           kwargs_title=None, kwargs_colorbar={"label": ""}, 
                                           kwargs_coordinate_arrows=None, cmap='PuOr') #PuOr

        axes[i][0].get_yaxis().set_visible(True)
        axes[i][0].grid(False)
        axes[i][0].set_yticks([])

    axes[0][0].set_title('Observed', fontsize=20)
    axes[0][1].set_title('Reconstructed', fontsize=20)
    axes[0][2].set_title('Normalized Residuals', fontsize=20)

    axes[0][0].set_ylabel('G-Band', fontsize=20)
    axes[1][0].set_ylabel('R-Band', fontsize=20)
    axes[2][0].set_ylabel('I-Band', fontsize=20)


    plt.tight_layout()
    
    # save figure if in script mode
    if script:
        plt.savefig(f"{coadd_id}_model.pdf", dpi=300, bbox_inches="tight")
    else:
        plt.savefig(f"modeling_data/{coadd_id}_model.pdf", dpi=300, bbox_inches="tight")
        plt.show()
    plt.close() 

# Similar figure but for Zooniverse: PNG | Observed | Reconstructed | Residuals
def model_plot_all_bands_zoo(modelPlot, coadd_id, image):
    out_dir = "" if script else "modeling_data/"
    band_names = ["G", "R", "I"]

    for i, band in enumerate(band_names):
        f, axes = plt.subplots(1, 4, figsize=(13, 3))

        rgb = make_lupton_rgb(image[2], image[1], image[0], Q=11., stretch=40.)
        axes[0].imshow(rgb, aspect='equal', origin='lower')
        axes[0].grid(False)

        vmin, vmax = old_style_limits(modelPlot, i)
        common = dict(kwargs_title=None, kwargs_colorbar={"label": ""},
                      kwargs_coordinate_arrows=None)

        modelPlot.data_plot(ax=axes[1], band_index=i, cmap=HEAT, vmin=vmin, vmax=vmax, **common)
        modelPlot.model_plot(ax=axes[2], band_index=i, image_names=True,
                             cmap=HEAT, vmin=vmin, vmax=vmax, **common)
        modelPlot.normalized_residual_plot(ax=axes[3], band_index=i, cmap="PuOr",
                                           vmin=-6, vmax=6, **common)

        # remove the colorbar axes created inside the plot methods
        for ax in list(f.axes):
            if ax not in axes:
                ax.remove()

        #Highlightning the residuals image
        for spine in axes[3].spines.values():
            spine.set_edgecolor('red')
            spine.set_linewidth(4)
        
        # hide ticks and tick labels on the remaining image axes
        for ax in axes:
            ax.grid(False)
            ax.tick_params(axis='both', which='both',
                           bottom=False, top=False, left=False, right=False,
                           labelbottom=False, labeltop=False,
                           labelleft=False, labelright=False)

        axes[0].set_title('Color image', fontsize=20)
        axes[1].set_title('Observed', fontsize=20)
        axes[2].set_title('Modeled', fontsize=20)
        axes[3].set_title('Normalized Residuals', fontsize=20)

        plt.tight_layout()
        plt.savefig(f"{out_dir}{coadd_id}_model_{band.lower()}.png", bbox_inches="tight", dpi=150)
        if not script:
            plt.show()
        plt.close(f)


# Current favorite for paper
@plt.style.context('default')
def model_plot_paper_8panel(modelPlot, coadd_id, image, complete_mask,
                            Q=11., stretch=40., typefile="pdf",
                            mask_thresh=0.2, curve_color="white", curve_lw=0.8,
                            crit_oversample=4, src_num_pix=100, src_delta_pix=0.03):
    """
    One-row publication figure (g, r, i = band indices 0, 1, 2):
    Segmented | Observed | Modeled (+critical curves) | Residuals g | Residuals r | Residuals i
    | De-lensed source (+caustics) | Deflector (modeled lens light)

    complete_mask: (>=3, ny, nx) segmentation output, channels [source, lens, noise].
    """
    def composite(g, r, i):
        return make_lupton_rgb(i, r, g, Q=Q, stretch=stretch)   # i->R, r->G, g->B

    bands = [modelPlot._band_plot_list[i] for i in range(3)]
    model_bands = [bp._model for bp in bands]
    src_bands, coords_src = get_delensed_source(modelPlot, num_pix=src_num_pix, delta_pix=src_delta_pix)
    _, lens_light_bands = get_deflector_subtracted(modelPlot, image)   # modeled deflector light only
    ny, nx = image[0].shape

    fig, axes = plt.subplots(1, 8, figsize=(16, 2.3))

    # 0) Segmented: same colours as plot_complete_mask_zoo (source / deflector / contaminants)
    ax = axes[0]
    ax.set_facecolor('black')
    source = np.ma.masked_less_equal(complete_mask[0], mask_thresh)
    lens   = np.ma.masked_less_equal(complete_mask[1], mask_thresh)
    noise  = np.ma.masked_less_equal(complete_mask[2], mask_thresh)
    ax.imshow(source, cmap=ListedColormap(['darkturquoise']), interpolation='nearest',  origin='lower')
    ax.imshow(lens,   cmap=ListedColormap(['goldenrod']),     interpolation='bilinear', origin='lower')
    ax.imshow(noise,  cmap=ListedColormap(['orchid']),        interpolation='bilinear', origin='lower')

    # 1) Observed, 2) Modeled, 6) De-lensed source, 7) Deflector (colour composites)
    for k, rgb in ((1, composite(*image[0:3])),
                   (2, composite(*model_bands)),
                   (6, composite(*src_bands)),
                   (7, composite(*lens_light_bands))):
        axes[k].imshow(rgb, origin="lower", aspect="equal")

    # 3-5) Normalised residuals per band (lenstronomy built-in)
    for k, band in zip((3, 4, 5), ("g", "r", "i")):
        modelPlot.normalized_residual_plot(ax=axes[k], band_index=k - 3, cmap="PuOr", vmin=-6, vmax=6,
                                           kwargs_title=None, kwargs_colorbar=None,
                                           kwargs_scale_bar=None, kwargs_coordinate_arrows=None)

    # critical curves on the modeled panel, caustics on the source panel
    cc = get_critical_curves_and_caustics(modelPlot, oversample=crit_oversample)
    draw_curves(axes[2], cc['crit']['pix'], color=curve_color, lw=curve_lw)
    axes[2].set_xlim(-0.5, nx - 0.5); axes[2].set_ylim(-0.5, ny - 0.5)
    for ra, dec in cc['caus']['arcsec']:
        x, y = coords_src.map_coord2pix(ra, dec)
        axes[6].plot(np.append(x, x[0]), np.append(y, y[0]), color=curve_color, lw=curve_lw)
    axes[6].set_xlim(-0.5, src_num_pix - 0.5); axes[6].set_ylim(-0.5, src_num_pix - 0.5)

    titles = ["Segmented", "Observed", "Modeled", "Residuals (g)", "Residuals (r)",
              "Residuals (i)", "De-lensed source", "Deflector"]
    for ax, title in zip(axes, titles):
        ax.set_title(title, fontsize=14)
        ax.grid(False)
        ax.set_xticks([]); ax.set_yticks([])

    pix_scale = bands[0]._delta_pix                                  # arcsec per data pixel (0.2637)
    for k in (0, 1, 2, 7):                                              # observed, modeled, deflector
        add_scale_bar(axes[k], 1. / pix_scale, nx)
    add_scale_bar(axes[6], 1. / src_delta_pix, src_num_pix)          # de-lensed source (own pixel grid)

    plt.tight_layout()
    out_dir = "" if script else "modeling_data/"
    fig.savefig(f"{out_dir}{coadd_id}_rgb_paper_8panel.{typefile}", bbox_inches="tight", dpi=300)
    if not script:
        plt.show()
    plt.close(fig)

# %%
def plot_mag_model(modelPlot, coadd_id, script):
    fig, ax = plt.subplots(figsize=(4, 4))
    modelPlot.magnification_plot(ax=ax, kwargs_title=None, kwargs_colorbar={"label": ""}, 
                                 kwargs_coordinate_arrows=None, cmap="PuOr", alpha=1.) # PuOr
    ax.set_title('Magnification Model', fontsize=20)

    if not script:
        plt.show()
    else:
        plt.savefig(str(coadd_id) + '_mag.png', format='png')
    plt.close()

# %%
def set_kwargs(rms, image, fwhm):
        # generate the coordinate grid and image properties
    _, _, RA_0, DEC_0, _, _, M_PIX2COORD, _ = util.make_grid_with_coordtransform(num_pix=NUM_PIX, delta_pix=DELTA_PIX, center_ra=0,
                                                                                 center_dec=0, subgrid_res=1, inverse=False)

    kwargs_data = {'background_rms': rms, 'exposure_time': EXP_TIME, 'ra_at_xy_0': RA_0, 'dec_at_xy_0': DEC_0, 
                   'transform_pix2angle': M_PIX2COORD, 'image_data': image}  
    kwargs_psf = {'psf_type': 'GAUSSIAN', 'fwhm': fwhm, 'pixel_size': DELTA_PIX, 'truncation': 4}
    return kwargs_data, kwargs_psf

# %%
def model(coadd_id):
    """
    ============================================================================
    Input:
        * COADD_OBJECT_ID to index FITS file
    ============================================================================
    Output: returns void
        * corner plot: TODO: image
        * parameter trace plots TODO: image
        * parameter results and reduced chi^2 TODO: .txt
        * model plots TODO: image
            * observed
            * reconstructed
            * residuals
            * magnification model
    ============================================================================
    """
    # Get data
    image, complete_mask, data = get_data(filename)
    row = data.iloc[0]
    #psf_dict = get_psfdata(filename_psf, coadd_id)
    #print(psf_dict)
    
    plot_mask(image, complete_mask) #For experts
    plot_all_zoo(image, complete_mask) #For Zooniverse
    
    for i in range(4):
        complete_mask[i]=np.reshape(normalize(complete_mask[i].flatten()), (NUM_PIX, NUM_PIX))

    g_img, r_img, i_img = image[0:3]

    # Warnings
    warnings = "Warnings:\n"
    
    # fwhm
    if 'FWHM_WMEAN_G' in data.columns:
        fwhm_g = data.loc[row, 'FWHM_WMEAN_G']
        fwhm_r = data.loc[row, 'FWHM_WMEAN_R']
        fwhm_i = data.loc[row, 'FWHM_WMEAN_I']
    else:
        fwhm_g = 1.25
        fwhm_r = 0.9  # guesses
        fwhm_i = 0.8
        warnings += "FWHM not found in data table. Using estimates...\n"

    # background
    rms_g, rms_r, rms_i = get_rms(image, complete_mask)
    print(f'rms_g: {rms_g}')
    print(f'rms_r: {rms_r}')    
    print(f'rms_i: {rms_i}')
    
    # lens
    lens_ra, lens_dec = get_lens_coords(complete_mask[1])
    center_ra, sigma_ra, min_ra, max_ra = get_stats(lens_ra)
    center_dec, sigma_dec, min_dec, max_dec = get_stats(lens_dec)

    # source
    theta_E, sigma_E = approx_theta_E(center_ra, center_dec, complete_mask[0])
    
    # set models to use
    lens_model_list = ['SIE', 'SHEAR']
    source_model_list = ['SERSIC_ELLIPSE']
    lens_light_model_list = ['SERSIC_ELLIPSE']
    
    # set numerics
    kwargs_numerics = {'supersampling_factor': 1, 'supersampling_convolution': False}

    # generate image data and psf for each band
    kwargs_data_g, kwargs_psf_g = set_kwargs(rms_g, g_img, fwhm_g)
    kwargs_data_r, kwargs_psf_r = set_kwargs(rms_r, r_img, fwhm_r)
    kwargs_data_i, kwargs_psf_i = set_kwargs(rms_i, i_img, fwhm_i)

    # Mask noisy objects
    mask_2d = np.ones((NUM_PIX, NUM_PIX))
    for i in range(NUM_PIX):
        for j in range(NUM_PIX):
            if complete_mask[2, i, j] > 0.5:
                mask_2d[i][j] = 0

    # add mask to each band
    if any(pix == 0 for pix in mask_2d.flatten()):
        kwargs_data_g, g_mask = add_mask(g_img, kwargs_data_g, kwargs_psf_g, kwargs_numerics, mask_2d)
        kwargs_data_r, r_mask = add_mask(r_img, kwargs_data_r, kwargs_psf_r, kwargs_numerics, mask_2d)
        kwargs_data_i, i_mask = add_mask(i_img, kwargs_data_i, kwargs_psf_i, kwargs_numerics, mask_2d)
        
        #plot_multiple([g_mask, r_mask, i_mask], coadd_id, ['Masked G-Band', 'Masked R-Band', 'Masked I-Band'])
        plot_rgb_image(image, [g_mask, r_mask, i_mask], coadd_id, 'Masked Image')
            
        image_likelihood_mask_list = [g_mask, r_mask, i_mask]

    
    # Parameters
    # lens mass - SIE parameters           
    fixed_lens = [{}]
    kwargs_lens_init = [{'theta_E': theta_E, 'e1': 0., 'e2': 0., 'center_x': center_ra, 'center_y': center_dec}]
    kwargs_lens_sigma = [{'theta_E': sigma_E, 'e1': 0.05, 'e2': 0.05, 'center_x': sigma_ra, 'center_y': sigma_dec}]
    kwargs_lower_lens = [{'theta_E': theta_E-(2*sigma_E), 'e1': -0.5, 'e2': -0.5, 'center_x': min_ra, 'center_y': min_dec}]
    kwargs_upper_lens = [{'theta_E': theta_E+(2*sigma_E), 'e1': 0.5, 'e2': 0.5, 'center_x': max_ra, 'center_y': max_dec}]

    #Shear
    fixed_lens.append({'ra_0': 0, 'dec_0': 0})
    kwargs_lens_init.append({'gamma1': 0., 'gamma2': 0.})
    kwargs_lens_sigma.append({'gamma1': 0.1, 'gamma2': 0.1})
    kwargs_lower_lens.append({'gamma1': -0.2, 'gamma2': -0.2})
    kwargs_upper_lens.append({'gamma1': 0.2, 'gamma2': 0.2})
    
    lens_params = [kwargs_lens_init, kwargs_lens_sigma, fixed_lens, kwargs_lower_lens, kwargs_upper_lens]
    
    # lens light
    fixed_lens_light = [{}]
    kwargs_lens_light_init = [{'R_sersic': 1, 'n_sersic': 1, 'e1': 0., 'e2': 0., 'center_x': center_ra, 'center_y': center_dec}]
    kwargs_lens_light_sigma = [{'R_sersic': 0.1, 'n_sersic': 0.1, 'e1': 0.1, 'e2': 0.1, 'center_x': sigma_ra, 'center_y': sigma_dec}]
    kwargs_lower_lens_light = [{'R_sersic': 0.0, 'n_sersic': .5, 'e1': -0.5, 'e2': -0.5, 'center_x': min_ra, 'center_y': min_dec}]
    kwargs_upper_lens_light = [{'R_sersic': 100, 'n_sersic': 10, 'e1': 0.5, 'e2': 0.5, 'center_x': max_ra, 'center_y': max_dec}]

    lens_light_params = [kwargs_lens_light_init, kwargs_lens_light_sigma, fixed_lens_light, kwargs_lower_lens_light, kwargs_upper_lens_light]

    # source light
    fixed_source = [{}]
    kwargs_source_init = [{'R_sersic': 2, 'n_sersic': 3,'e1': 0., 'e2': 0., 'center_x': center_ra, 'center_y': center_dec}]
    kwargs_source_sigma = [{'R_sersic': 0.1, 'n_sersic': 0.1, 'e1': 0.1, 'e2': 0.1, 'center_x': sigma_ra, 'center_y': sigma_dec}]
    kwargs_lower_source = [{'R_sersic': 0, 'n_sersic': 0.5, 'e1': -0.5, 'e2': -0.5, 'center_x': min_ra, 'center_y': min_dec}]
    kwargs_upper_source = [{'R_sersic': 10, 'n_sersic': 10, 'e1': 0.5, 'e2': 0.5, 'center_x': max_ra, 'center_y': max_dec}]
    
    source_params = [kwargs_source_init, kwargs_source_sigma, fixed_source, kwargs_lower_source, kwargs_upper_source]

    # combine params
    kwargs_params = {'lens_model': lens_params, 'source_model': source_params, 'lens_light_model': lens_light_params}
    kwargs_model = {'lens_model_list': lens_model_list, 'lens_light_model_list': lens_light_model_list, 
                    'source_light_model_list': source_model_list, 'additional_images_list': [False], 'fixed_magnification_list': [False]}
    
    kwargs_constraints = {'joint_lens_with_light': [[0, 0, ['center_x', 'center_y']]]}

    kwargs_likelihood = {'check_bounds': True,
                         'source_marg': False,
                         #'check_matched_source_position': True,  # punish models with non-physical image positions - old 
                         'check_positive_flux': True,  # punish models with non-physical fluxes
                         #'source_position_tolerance': 0.001,
                         #'source_position_sigma': 0.001,
                         'image_likelihood': True, #default anyways
                         'image_likelihood_mask_list': image_likelihood_mask_list
                        }
    
    # Combine bands for modeling
    g_band = [kwargs_data_g, kwargs_psf_g, kwargs_numerics]
    r_band = [kwargs_data_r, kwargs_psf_r, kwargs_numerics]
    i_band = [kwargs_data_i, kwargs_psf_i, kwargs_numerics]
    multi_band_list = [g_band, r_band, i_band]
    kwargs_data_joint = {'multi_band_list': multi_band_list, 'multi_band_type': 'multi-linear'}

    # Fitting
    walkerRatio = 10
    particles = 500 #500
    iterations = 500 #500
    burn = 400 #400
    run = 1000 #1000

    fitting_seq = FittingSequence(kwargs_data_joint, kwargs_model, kwargs_constraints, kwargs_likelihood, kwargs_params)
    fitting_kwargs_list = [['PSO', {'sigma_scale': 1., 'n_particles': particles, 'n_iterations': iterations}],
                           ['MCMC', {'n_burn': burn, 'n_run': run, 'walkerRatio': walkerRatio, 'sigma_scale': .1}]]

    chain_list = fitting_seq.fit_sequence(fitting_kwargs_list)
    kwargs_result = fitting_seq.best_fit()
  
    # Show final results
    modelPlot = ModelPlot(multi_band_list, kwargs_model, kwargs_result, image_likelihood_mask_list=image_likelihood_mask_list)

    # plot&save observed, reconstructed, normalized residuals, for each band
    model_plot_all_bands(modelPlot, coadd_id)
    model_plot_all_bands_zoo(modelPlot, coadd_id, image) #For zooniverse
    #model_plot_paper(modelPlot, coadd_id, image)
    model_plot_paper_8panel(modelPlot, coadd_id, image, complete_mask)

    # save mag model
    #plot_mag_model(modelPlot, coadd_id, script)
    
    # Results of MCMC chain
    sampler_type, samples_mcmc, param_mcmc, dist_mcmc = chain_list[1]

    # individual trace plots:
    # @author: Anowar Shajib
    n_params = samples_mcmc.shape[1]
    n_walkers = walkerRatio * n_params  
    n_step = int(samples_mcmc.shape[0] / n_walkers)

    print(f'number of steps: {n_step}')
    print(f'number of walkers: {n_walkers}')
    print(f'number of parameters: {n_params}')

    chain = np.empty((n_walkers, n_step, n_params))

    for i in np.arange(n_params):
        samples = samples_mcmc[:, i].T
        chain[:,:,i] = samples.reshape((n_step, n_walkers)).T

    mean_pos = np.zeros((n_params, n_step))
    median_pos = np.zeros((n_params, n_step))
    std_pos = np.zeros((n_params, n_step))
    q16_pos = np.zeros((n_params, n_step))
    q84_pos = np.zeros((n_params, n_step))
    
    for i in np.arange(n_params):
        for j in np.arange(n_step):
            mean_pos[i][j] = np.mean(chain[:, j, i])
            median_pos[i][j] = np.median(chain[:, j, i])
            std_pos[i][j] = np.std(chain[:, j, i])
            q16_pos[i][j] = np.percentile(chain[:, j, i], 16.)
            q84_pos[i][j] = np.percentile(chain[:, j, i], 84.)
    
    plt.style.use(astropy_mpl_style)
    fig, ax = plt.subplots(n_params, sharex=True, figsize=(8, 6))

    burnin = -1
    last = n_step

    medians = []

    param_values = [median_pos[0][last-1], (q84_pos[0][last-1]-q16_pos[0][last-1])/2,
                    median_pos[1][last-1], (q84_pos[1][last-1]-q16_pos[1][last-1])/2]

    for i in range(n_params):
        print(param_mcmc[i], '{:.4f} ± {:.4f}'.format(median_pos[i][last-1],
                                                      (q84_pos[i][last-1]-q16_pos[i][last-1])/2))
       
        ax[i].plot(median_pos[i][:last], c='g')
        ax[i].axhline(np.median(median_pos[i][burnin:last]), c='r', lw=1)
        ax[i].fill_between(np.arange(last), q84_pos[i][:last], q16_pos[i][:last], alpha=0.4)
        ax[i].set_ylabel(param_mcmc[i], fontsize=10)
        ax[i].set_xlim(0, last)

        medians.append(np.median(median_pos[i][burnin:last]))

    # only save figure if in script mode
    fig.set_size_inches((12., 2*len(param_mcmc)))
    if script:
        plt.savefig(str(coadd_id) + '_tracePlot.png', format='png')
    else:
        plt.show()
    plt.close()

    """
    # complete corner plot
    n_sample = len(samples_mcmc)
    samples_mcmc_cut = samples_mcmc[int(n_sample * 1/2.):]
    corner_plot = corner.corner(samples_mcmc_cut[:, :], labels=param_mcmc[:], show_titles=True)
    if script:
        plt.savefig(f"{coadd_id}_corner.pdf", dpi=300, bbox_inches="tight")
    else:
        plt.savefig(f"modeling_data/{coadd_id}_corner.pdf", dpi=300, bbox_inches="tight")
        plt.show()
    plt.close() 
    """

    # Smaller corner plot
    fig = plt.figure(figsize=(8, 8))
    keep = ['theta_E_lens0', 'e1_lens0', 'e2_lens0', 'gamma1_lens1', 'gamma2_lens1']
    idx = [param_mcmc.index(name) for name in keep]
    n_sample = len(samples_mcmc)
    samples_mcmc_cut = samples_mcmc[int(n_sample * 1/2.):]
    corner_plot = corner.corner(samples_mcmc_cut[:, idx], labels=[param_mcmc[i] for i in idx], show_titles=True, label_kwargs={"fontsize": 14, "labelpad": 600},
                                 fig=fig)
    for ax in fig.axes:
        ax.tick_params(axis="both", labelsize=9)
    if script:
        plt.savefig(f"{coadd_id}_corner.pdf", dpi=300, bbox_inches="tight")
    else:
        plt.savefig(f"modeling_data/{coadd_id}_corner.pdf", dpi=300, bbox_inches="tight")
        plt.show()
    plt.close() 
    
    # save data to txt file:
    with open (str(coadd_id) + '_fitting.txt', 'w') as file:
        file.write('Parameters:\n')
        for i in range(n_params):
            file.write(f'{param_mcmc[i]}: {median_pos[i][last-1]} ± {(q84_pos[i][last-1]-q16_pos[i][last-1])/2}\n')

        file.write(f'number of steps: {n_step}\n')
        file.write(f'number of walkers: {n_walkers}\n')
        file.write(f'number of parameters: {n_params}\n')
    
        kwargs_result = fitting_seq.best_fit(bijective=True)
        args_result = fitting_seq.param_class.kwargs2args(**kwargs_result)
        logL = fitting_seq.likelihood_class.logL(args_result, verbose=True)
        num_eff_points = fitting_seq.likelihood_class.effective_num_data_points()

        file.write(f'Log likelihood of all data: {logL}\n')
        file.write(f'Number of effective data points: {num_eff_points}\n')
        file.write(f'Reduced X^2 of all data: {(-2*logL/num_eff_points)}\n')

        file.write(warnings) # TESTING

        for i, band_plot in enumerate(modelPlot._band_plot_list):
            file.write(f'Reduced chi^2 of band {i}: {band_plot.reduced_x2}\n')

# %%
# set filepath
if cluster:
    filepath = ''
    coadd_id = int(sys.argv[1]) #'b_segmented.fits'
    filepath_psf = ''
else:
    filepath = '/Users/jimenagonzalez/research/DSPL/Hybrid_SL_Modeling/Segmentation/ML/Output_running/'
    coadd_id = str(919882930) + '_2'
    filepath_psf = '/Users/jimenagonzalez/research/DSPL/Hybrid_SL_Modeling/data/candidates_data/'

filename = filepath + str(coadd_id) + '.fits'
print(filename)
#filename_psf = filepath_psf + 'mycand_psf.csv' #Other file: sledcand_psf.csv
#plot_mask(original[index], segmented[index])

start = time.perf_counter()
model(coadd_id)
end = time.perf_counter()

print(f"Runtime: {(end - start)/60:.4f} minutes")
with open (str(coadd_id) + '_fitting.txt', 'a') as file:
    file.write(f'Runtime: {(end - start)/60:.4f} minutes\n')

plt.close('all')


