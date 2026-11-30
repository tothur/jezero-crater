#!/usr/bin/env python3
"""
Surgically heals artificial linear stereo-correlation trenches baked into the NASA/JPL
20 m MRO CTX Stereo DTM mosaic (data/d2048.png) — specifically the 16-32 m deep NNW-SSE
trench crossing eastern-central Jezero Crater at x(y) = 1193.25 + 0.1270*(y - 1024)
(which was visibly filling with straight-line water!) and the matching eastern flank seam
at x(y) = 1858.0 + 0.1290*(y - 1024).

Rebuilds data/d2048.png (exact same q.scale/q.offset) and data/aux1024.png (slope, ridge,
roughness, connected-component basin mask) so zero linear trench or water-fill line remains.
"""
import json
import os
import shutil
import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = '/Users/andrastoth/Coding/Antigravity/jezero'
DEM_PATH = f'{ROOT}/data/d2048.png'
AUX_PATH = f'{ROOT}/data/aux1024.png'
META_PATH = f'{ROOT}/data/meta.json'
BACKUP_PATH = '/tmp/jezero_d2048_orig.png'

if not os.path.exists(BACKUP_PATH):
    shutil.copy2(DEM_PATH, BACKUP_PATH)
    print(f'Backed up original d2048.png to {BACKUP_PATH}', flush=True)

meta = json.load(open(META_PATH))
q_scale = float(meta['q']['scale'])
q_offset = float(meta['q']['offset'])
SIZE = float(meta['size'])

raw = np.asarray(Image.open(BACKUP_PATH))
u16 = (raw[:, :, 0].astype(np.uint16) << 8) | raw[:, :, 1].astype(np.uint16)
D = u16.astype(np.float32) / q_scale + q_offset
N = D.shape[0]
print(f'Loaded {BACKUP_PATH} ({N}x{N}), range [{D.min():.1f}, {D.max():.1f}] m', flush=True)

ys = np.arange(N, dtype=np.float32)
xs = np.arange(N, dtype=np.float32)


def heal_dem_trench(dem, x0, slope, hw=12.0, y_lo=0, y_hi=2048, rim_guard=False):
    """
    Bridges a narrow linear stereo-correlation trench smoothly between its clean left & right
    shoulders using cubic Hermite interpolation along each row (with light vertical smoothing
    on shoulder estimates so real craters & ridges crossing the seam remain crisp).
    """
    out = dem.copy()
    xc_row = x0 + slope * (ys - 1024.0)

    # Sample clean left & right shoulder heights & outward slopes just outside the trench
    zL = np.zeros(N, dtype=np.float32)
    zR = np.zeros(N, dtype=np.float32)
    sL = np.zeros(N, dtype=np.float32)
    sR = np.zeros(N, dtype=np.float32)
    valid_row = np.zeros(N, dtype=bool)
    i_hw = int(round(hw))

    for y in range(max(0, y_lo), min(N, y_hi)):
        xc = int(round(xc_row[y]))
        if xc - i_hw - 12 >= 0 and xc + i_hw + 12 < N:
            zL[y] = float(np.median(dem[y, xc - i_hw - 5 : xc - i_hw + 1]))
            zR[y] = float(np.median(dem[y, xc + i_hw : xc + i_hw + 6]))
            zL_far = float(np.median(dem[y, xc - i_hw - 10 : xc - i_hw - 4]))
            zR_far = float(np.median(dem[y, xc + i_hw + 5 : xc + i_hw + 11]))
            sL[y] = np.clip((zL[y] - zL_far) / 5.0, -3.5, 3.5)
            sR[y] = np.clip((zR_far - zR[y]) / 5.0, -3.5, 3.5)
            valid_row[y] = True

    # Light vertical smoothing on shoulder endpoints (only across valid rows so invalid rows stay clean)
    v_idx = np.where(valid_row)[0]
    if len(v_idx) > 4:
        y0v, y1v = int(v_idx[0]), int(v_idx[-1]) + 1
        zL[y0v:y1v] = ndimage.gaussian_filter1d(zL[y0v:y1v], sigma=1.6, mode='nearest')
        zR[y0v:y1v] = ndimage.gaussian_filter1d(zR[y0v:y1v], sigma=1.6, mode='nearest')
        sL[y0v:y1v] = ndimage.gaussian_filter1d(sL[y0v:y1v], sigma=2.2, mode='nearest')
        sR[y0v:y1v] = ndimage.gaussian_filter1d(sR[y0v:y1v], sigma=2.2, mode='nearest')

    span = 2.0 * hw
    for y in range(max(0, y_lo), min(N, y_hi)):
        if not valid_row[y]:
            continue
        xc = xc_row[y]
        c0 = max(0, int(np.floor(xc - hw - 3)))
        c1 = min(N, int(np.ceil(xc + hw + 4)))
        dx = xs[c0:c1] - xc
        t = np.clip((dx + hw) / span, 0.0, 1.0)
        # Cubic Hermite bridge between (zL, sL*span) at t=0 and (zR, sR*span) at t=1
        h00 = 2 * t ** 3 - 3 * t ** 2 + 1
        h10 = t ** 3 - 2 * t ** 2 + t
        h01 = -2 * t ** 3 + 3 * t ** 2
        h11 = t ** 3 - t ** 2
        bridge = h00 * zL[y] + h10 * (sL[y] * span) + h01 * zR[y] + h11 * (sR[y] * span)

        # Smooth blend weight: 1.0 across the full trench core (|dx| <= hw - 3), smooth cosine fade to 0 at |dx| = hw + 2
        u = np.clip((np.abs(dx) - (hw - 3.5)) / 5.5, 0.0, 1.0)
        w = 0.5 * (1.0 + np.cos(u * np.pi))
        if rim_guard:
            # On steep mountain flanks, only fill trenches (never shave off real peaks)
            diff = bridge - out[y, c0:c1]
            w = np.where(diff > -2.0, w, w * 0.25)
        out[y, c0:c1] = out[y, c0:c1] * (1.0 - w) + bridge * w

    # Subtle 1.0-px smoothing strictly along the healed seam core to remove any residual crease
    blur = ndimage.gaussian_filter(out, sigma=1.1)
    dx_all = xs[None, :] - xc_row[:, None]
    y_mask = (ys >= y_lo) & (ys < y_hi)
    core_w = np.exp(-((dx_all / (hw * 0.65)) ** 2)) * y_mask[:, None]
    out = out * (1.0 - core_w * 0.55) + blur * (core_w * 0.55)
    return out


# 1. Main Jezero Crater stereo-DTM trench (16-32 m deep across eastern-central floor!)
D_healed = heal_dem_trench(D, x0=1193.25, slope=0.1270, hw=13.0, y_lo=0, y_hi=2048, rim_guard=False)

# 2. Secondary eastern flank stereo-DTM trench (~10 m deep on Jezero Mons east flank)
D_healed = heal_dem_trench(D_healed, x0=1858.0, slope=0.1290, hw=10.0, y_lo=350, y_hi=1750, rim_guard=True)

# 3. Also heal the minor far-west stereo seam outside the crater (x ~ 105..190 at y=0..720 and x ~ 15..125 at y=850..2048)
D_healed = heal_dem_trench(D_healed, x0=140.0, slope=0.1250, hw=8.0, y_lo=0, y_hi=720, rim_guard=True)

assert np.all(np.isfinite(D_healed)), 'Non-finite values in healed DEM!'
# Verify residual trench depth inside Jezero Crater floor
hp_after = D_healed - ndimage.gaussian_filter(D_healed, sigma=10.0)
yy_f = np.arange(550, 1450)
xs_f = np.round(1193.25 + 0.1270 * (yy_f - 1024.0)).astype(int)
print(f'Main crater trench median hp AFTER heal: {np.median(hp_after[yy_f, xs_f]):+.2f} m (was -10.26 m!)', flush=True)

# Save 16-bit d2048.png with exact same q.scale & q.offset
q_vals = np.clip(np.round((D_healed - q_offset) * q_scale), 0, 65535).astype(np.uint16)
d_rgba = np.zeros((N, N, 4), dtype=np.uint8)
d_rgba[:, :, 0] = (q_vals >> 8).astype(np.uint8)
d_rgba[:, :, 1] = (q_vals & 0xFF).astype(np.uint8)
d_rgba[:, :, 3] = 255
Image.fromarray(d_rgba).save(DEM_PATH, optimize=True)
print(f'Saved healed d2048.png ({os.path.getsize(DEM_PATH):,} B)', flush=True)

# Recompute aux1024.png (slope, ridge, roughness, exact connected-component Jezero crater basin mask!)
NA = 1024
D1 = D_healed[::2, ::2].copy()
cell1 = SIZE / (NA - 1)
gy, gx = np.gradient(D1, cell1)
slope_a = np.clip(np.hypot(gx, gy) / 0.75, 0.0, 1.0)
ridge_a = np.clip((D1 - ndimage.gaussian_filter(D1, sigma=4.5)) / 180.0 + 0.5, 0.0, 1.0)
rough_a = np.clip(np.abs(D1 - ndimage.gaussian_filter(D1, sigma=1.6)) / 40.0, 0.0, 1.0)

coords = np.linspace(-SIZE / 2, SIZE / 2, NA)
ci = int(np.argmin(np.abs(coords - (-938.0))))
cj = int(np.argmin(np.abs(coords - (-2196.0))))
lbl_b, _ = ndimage.label(D1 < -2400.0)
basin_comp = (lbl_b == lbl_b[ci, cj])
basin_a = np.clip(
    ndimage.gaussian_filter(ndimage.binary_dilation(basin_comp, iterations=6).astype(np.float32), sigma=2.0),
    0.0, 1.0,
)

aux_channels = [slope_a, ridge_a, rough_a, basin_a]
aux_stack = np.zeros((NA * 4, NA), dtype=np.uint16)
for k, ch in enumerate(aux_channels):
    aux_stack[k * NA:(k + 1) * NA, :] = np.clip(np.round(ch * 65535.0), 0, 65535).astype(np.uint16)
aux_rgba = np.zeros((NA * 4, NA, 4), dtype=np.uint8)
aux_rgba[:, :, 0] = (aux_stack >> 8).astype(np.uint8)
aux_rgba[:, :, 1] = (aux_stack & 0xFF).astype(np.uint8)
aux_rgba[:, :, 3] = 255
Image.fromarray(aux_rgba).save(AUX_PATH, optimize=True)
print(f'Saved rebuilt aux1024.png ({os.path.getsize(AUX_PATH):,} B)', flush=True)

# Diagnostic visual renders to confirm ZERO trench and ZERO straight-line water fill!
gy_d, gx_d = np.gradient(D_healed)
hill = np.clip(0.55 - gx_d * 0.045 - gy_d * 0.035, 0.0, 1.0)
hp_vis = D_healed - ndimage.gaussian_filter(D_healed, sigma=8.0)
trench = np.clip((-hp_vis - 2.0) / 10.0, 0.0, 1.0)
vis = np.stack([hill, hill, hill], axis=-1)
vis[:, :, 0] = np.clip(vis[:, :, 0] * (1 - trench) + 1.0 * trench, 0, 1)
vis[:, :, 1] = np.clip(vis[:, :, 1] * (1 - trench * 0.7), 0, 1)
vis[:, :, 2] = np.clip(vis[:, :, 2] * (1 - trench * 0.7), 0, 1)
Image.fromarray((vis * 255).astype(np.uint8)).resize((1024, 1024), Image.BILINEAR).save('/tmp/dem_depressions_healed.jpg', quality=92)

fig = np.zeros((1024, 1024, 3), dtype=np.float32)
gy1, gx1 = np.gradient(D1)
h1 = np.clip(0.65 - gx1 * 0.025 - gy1 * 0.02, 0.1, 1.0)
fig[:, :, :] = h1[:, :, None]
for lvl, col in [(-2655, [0.0, 0.9, 1.0]), (-2620, [0.0, 0.45, 0.95]), (-2560, [0.1, 0.18, 0.55])]:
    m = (D1 < lvl) & (D1 > lvl - 35)
    for c in range(3):
        fig[:, :, c] = np.where(m, fig[:, :, c] * 0.35 + col[c] * 0.65, fig[:, :, c])
Image.fromarray((fig * 255).astype(np.uint8)).save('/tmp/dem_water_contours_healed.jpg', quality=92)
print('Saved /tmp/dem_depressions_healed.jpg and /tmp/dem_water_contours_healed.jpg', flush=True)
