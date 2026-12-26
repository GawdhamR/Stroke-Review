# Stroke Review

Which part of a predicted stroke lesion mask should a reviewer inspect first? This research code compares two ways of ranking 3D image blocks under the same inspection budget. One uses uncertainty in the predicted probabilities. The other uses the geometry of the predicted boundary.

## Synthetic example

Use Python 3.12 in a fresh virtual environment. From the repository root, run

```sh
python -m pip install -r requirements.txt
python synthetic_check.py
```

The check generates its own example in memory. It compares six results with independent block replacement and checks that the selected physical volumes match. No download of research data is required.

## Evaluation

`review.py` implements both ranking policies. `evaluate.py` accepts an image, a binary prediction, a lesion probability map and a reference mask. They must already be aligned on the same 3D grid. The program does no registration. Use only data you are authorized to process and keep the inputs and output files outside the repository.

```sh
python evaluate.py --image T1.nii.gz --prediction prediction.nii.gz --probability probability.nii.gz --reference reference.nii.gz --output results.csv --case LOCAL_ALIAS
```

The comparison uses 8 × 8 × 8 voxel blocks with inspection budgets of 5.12, 10.24 and 20.48 mL. The simulation replaces selected voxels with reference values. The case alias determines the fallback seed. Physical block sizes vary with voxel spacing.

## Limits and provenance

The results describe simulated correction with a perfect reference. The experiment does not measure human editing time or clinical outcomes. No segmentation model, subject records, scans, weights, manuscripts or cohort results are distributed here. This release covers the principal comparison. Additional experimental analyses are outside its scope.

Development used AI assistance for planning, implementation, testing and documentation. This software has no clinical validation or expert endorsement. Use only for research.

## License

The original source in this repository is released under [GPL version 3 only](LICENSE). External models, libraries and datasets retain their own terms.
