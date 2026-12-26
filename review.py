"""Fixed review policies and oracle arithmetic; analysis only, no model."""
from __future__ import annotations
import hashlib, math
import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
from scipy.special import xlogy
SALT="advisor-free-native-extension-v1:geometry:"

def support(data: np.ndarray) -> np.ndarray:
    labels, n = ndi.label(np.isfinite(data) & (data > 0))
    if n == 0:
        raise ValueError("Empty native image support")
    counts = np.bincount(labels.ravel())
    counts[0] = 0
    return ndi.binary_fill_holes(labels == counts.argmax())

def block_grid(shape: tuple[int, ...]) -> np.ndarray:
    ny, nz = [(int(s) + 7) // 8 for s in shape[1:]]
    return ((np.arange(shape[0], dtype=np.int32)[:, None, None] // 8 * ny
             + np.arange(shape[1], dtype=np.int32)[None, :, None] // 8) * nz
            + np.arange(shape[2], dtype=np.int32)[None, None, :] // 8)

def counts(block: np.ndarray, mask: np.ndarray, n: int) -> np.ndarray:
    return np.bincount(block[mask], minlength=n).astype(np.int64)

def rank(im: nib.Nifti1Image, pred: np.ndarray, prob: np.ndarray,
         case: str, seed_prefix: str = SALT) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    brain = support(im.get_fdata(dtype=np.float32))
    block = block_grid(im.shape)
    sizes = np.bincount(block.ravel())
    n = len(sizes)
    structure = ndi.generate_binary_structure(3, 1)
    band = ndi.binary_dilation(pred, structure, iterations=2) ^ ndi.binary_erosion(
        pred, structure, iterations=2)
    universe = np.flatnonzero((sizes == 512) & (counts(block, brain | band, n) > 0)).astype(np.int32)
    if len(universe) < 100:
        raise ValueError("Fewer than 100 eligible review blocks")
    boundary_score = counts(block, band, n)
    entropy = -(xlogy(prob, prob) + xlogy(1 - prob, 1 - prob)) / np.log(2)
    entropy_score = np.bincount(block.ravel(), weights=entropy.ravel(), minlength=n)
    entropy_order = universe[np.lexsort((universe, -entropy_score[universe]))]
    boundary = universe[boundary_score[universe] > 0]
    boundary = boundary[np.lexsort((boundary, -boundary_score[boundary]))]
    if seed_prefix == "native-confidence-v1:":
        seed_text = f"{seed_prefix}{case}:0"
    else:
        seed_text = f"{seed_prefix}{case}"
    seed = int(hashlib.sha256(seed_text.encode()).hexdigest()[:16], 16)
    random = np.random.default_rng(seed).permutation(universe)
    geometry_order = np.concatenate([boundary, random[boundary_score[random] == 0]])
    assert np.array_equal(np.sort(entropy_order), universe)
    assert np.array_equal(np.sort(geometry_order), universe)
    return universe, {"entropy": entropy_order, "geometry": geometry_order}

def terminal_indices(block_id: int, shape: tuple[int, ...]) -> np.ndarray:
    dims = tuple((s + 7) // 8 for s in shape)
    start = np.asarray(np.unravel_index(int(block_id), dims)) * 8
    assert np.all(start + 8 <= np.asarray(shape))
    x = np.arange(start[0], start[0] + 8)[:, None, None]
    y = np.arange(start[1], start[1] + 8)[None, :, None]
    z = np.arange(start[2], start[2] + 8)[None, None, :]
    return ((x * shape[1] + y) * shape[2] + z).ravel()

def dice(tp: int, fn: int, fp: int) -> float:
    den = 2 * tp + fn + fp
    return 2 * tp / den if den else 1.0

def measure(pred: np.ndarray, truth: np.ndarray, order: np.ndarray,
            block: np.ndarray, voxel_ml: float, target: float,
            direct_check: bool = True, labels: np.ndarray | None = None,
            component_count: int = 0) -> dict:
    fn = truth & ~pred
    fp = pred & ~truth
    tp0 = int(np.count_nonzero(pred & truth))
    fn0, fp0 = int(fn.sum()), int(fp.sum())
    n = int(block.max()) + 1
    fb, pb = counts(block, fn, n), counts(block, fp, n)
    cf = np.r_[0, np.cumsum(fb[order])]
    cp = np.r_[0, np.cumsum(pb[order])]
    budget = int(np.floor(target / voxel_ml))
    full, part = divmod(budget, 512)
    if full + int(part > 0) > len(order):
        raise ValueError("Budget exceeds candidate universe")
    ids = terminal_indices(int(order[full]), pred.shape)[:part] if part else np.array([], dtype=np.int64)
    recovered = int(cf[full]) + int(fn.ravel()[ids].sum())
    removed = int(cp[full]) + int(fp.ravel()[ids].sum())
    final_fn, final_fp = fn0 - recovered, fp0 - removed
    result = {
        "target_ml": target,
        "reviewed_voxels": budget,
        "reviewed_ml": budget * voxel_ml,
        "baseline_dice": dice(tp0, fn0, fp0),
        "dice": dice(tp0 + recovered, final_fn, final_fp),
        "baseline_fn_voxels": fn0,
        "baseline_fp_voxels": fp0,
        "fn_recovered": recovered,
        "fp_removed": removed,
        "remaining_fn_voxels": final_fn,
        "remaining_fp_voxels": final_fp,
        "baseline_absolute_volume_error_ml": abs(fp0 - fn0) * voxel_ml,
        "corrected_absolute_volume_error_ml": abs(final_fp - final_fn) * voxel_ml,
        "round_down_dice": dice(tp0 + int(cf[full]), fn0 - int(cf[full]), fp0 - int(cp[full])),
        "round_up_dice": dice(tp0 + int(cf[full + int(part > 0)]),
                              fn0 - int(cf[full + int(part > 0)]),
                              fp0 - int(cp[full + int(part > 0)])),
    }
    if direct_check:
        selected = np.isin(block, order[:full])
        selected.ravel()[ids] = True
        corrected = pred.copy()
        corrected[selected] = truth[selected]
        assert selected.sum() == budget
        dtp = int(np.count_nonzero(corrected & truth))
        dfn = int(np.count_nonzero(truth & ~corrected))
        dfp = int(np.count_nonzero(corrected & ~truth))
        assert dfn == final_fn and dfp == final_fp
        assert np.isclose(dice(dtp, dfn, dfp), result["dice"], atol=1e-12, rtol=0)
        if labels is not None:
            before = np.bincount(labels[pred & truth], minlength=component_count + 1)[1:]
            after = np.bincount(labels[corrected & truth], minlength=component_count + 1)[1:]
            result.update(reference_components_26connected=component_count,
                baseline_completely_missed_components=int((before == 0).sum()),
                remaining_completely_missed_components=int((after == 0).sum()))
    return result
