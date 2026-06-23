# CT Correction SciPy

SciPy implementation of the Luethi-style detector distortion correction workflow.

The project uses the study PDF and `Dotplate_500_1000.tif` in this folder as its
source data. It follows the same calibration/application split as
`ct-correction-Luethi`: the long calibration step writes a dense lookup table,
and later scans can be corrected quickly from that lookup.

I also want to address that scipy,interpolate,Rbf is an old function that has been
replaced by scipy.interpolate.RbfInterpolate, which might be better for scalability.

## SciPy functions used

- `scipy.optimize.minimize` refines the reference-to-detector projective fit.
- `scipy.interpolate.Rbf` smooths the sparse measured residual vectors into a
  complete residual field on the reference grid.
- `scipy.interpolate.interpn` samples that residual field while building the
  lookup table and samples image pixels when applying the lookup.

With only one supplied dot-plate scan, this implementation cannot separate the
SDD-dependent detector topography from the constant in-plane distortion described
by Luethi et al. The saved lookup table is therefore valid for the supplied scan
geometry. The code stores SDD metadata so the multi-SDD extension can be added
later.

## Run calibration and correction

```powershell
python run_pipeline.py
```

Outputs are written to `results/`:

- `summary_scipy.txt`
- `scipy_reference_lookup.npz`
- `residual_vectors_scipy_px.csv`
- `overlay_reference_on_tif_scipy.png`
- `distortion_vector_field_scipy.png`
- `distortion_magnitude_map_scipy.png`
- `corrected_dotplate_scipy.tif`

## Fast application only

After the lookup table exists:

```powershell
python apply_lookup.py "E:\path\to\scan.tif"
```
