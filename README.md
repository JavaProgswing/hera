# HERA-Net · Days 1 and 2

## Day 2 · Local workflow

Open Day2-EDA.ipynb for the executed analysis and reports/reading-sheet.md for the paper review. The CSV represents complete raw volumes, including zeros. The montage and reload plots remain local under reports/figures. Inspect the QA montage before any training.

1. The read-only data/split.json is already committed. Keep the same subject assignments. Run scripts/split.py only on a fresh copy without that manifest and with a verified data_audit.csv. Never replace an existing split. On a fresh clone restore read-only mode using (Get-Item data/split.json).IsReadOnly = $true in PowerShell.
2. Run python scripts/preprocess.py D:\Datasets\BraTS2021\BraTS2021_Training_Data.tar for the in-memory pass. It checks all subjects, retains three array pairs in data/cache and exports one axial slice from each of 12 randomly sampled training subjects. Run python scripts/visual_qa.py to plot them. This is already done locally.
3. For a persistent cache double-click Cache-BraTS.cmd from the local hera folder. The launcher uses the working Python on PATH and writes the arrays to D:\Datasets\BraTS2021\HERA-cache. Follow logs/cache.log. If it stops, read that log before retrying. Existing cache folders are checked and never replaced. A partial folder needs a fresh empty destination and a new run. No account, CUDA or Claude login is needed for preprocessing.
4. A successful run writes reports/cache-receipt.json. Recheck independently with python scripts/cache_check.py D:\Datasets\BraTS2021\HERA-cache. To run manually, pass --cache followed by a new directory to the preprocessing command in step 2. Only run one preprocessing job at a time.

Each case has an image array (4,Z,Y,X) in T1, T1ce, T2, FLAIR order, an aligned uint8 label array (Z,Y,X) and a JSON sidecar containing crop origin, original dimensions, affine in XYZ order and per-channel statistics. Cache values use ET index 3. Restore raw code 4 before export. For placement back into the full volume insert the cropped mask at origin_zyx, transpose ZYX back to XYZ and reuse affine_xyz.

Portable copies omit case identifiers, split assignments, scan-derived views and the per-case CSV. The included executed notebook still displays aggregate charts. On a new workstation audit the original archive before rerunning the notebook.

## Day 1


Start in the hera directory. Read [the five-line summary and MRI guide](reports/study-notes.md) and [the daily report](reports/daily/day01.md). This is a preparation workspace. No model has been trained or evaluated.

## Look at the data first

Open results/review.html in Edge or Chrome on this computer. Use the slider or arrow keys and toggle Show labels. Each panel shows the same axial slice. The preview reorients the display to RAS and clips each MRI at its positive 99.5th percentile. Audit statistics use the original volumes, including background. All raw and derived images stay local.

| Case ending | Start here | Question |
| --- | --- | --- |
| 00000 | Slice 75 | Can you find the enhancing rim around the central region on T1ce? |
| 00002 | Slice 79 | Why does the whole tumour extend much farther than the core? |
| 01433 | Slice 78 | Which raw labels contribute to WT if there is no enhancement? |

To do the requested 3D Slicer check, use the existing Slicer-5.12.4-win-amd64.exe installer in Downloads if needed. Choose a location with sufficient space on D. Open Slicer, drag in all five files from one data/inspection subfolder, select LabelMap for the segmentation and Volume for the other four files. Switch the background to T1ce and toggle the label layer. Repeat for all three cases. Alternatively run the following from PowerShell after setting the actual path and case.

~~~powershell
$env:HERA_CASE = 'BraTS2021_00000'
& 'D:\Slicer\Slicer.exe' --python-script "$PWD\scripts\open_slicer.py"
~~~

Use BraTS2021_00002 and BraTS2021_01433 for the other sessions. The separate headless check in scripts/slicer_qa.py loaded all three cases in 3D Slicer 5.12.4 and verified their geometry and labels.

## Finish the environment

This computer already runs the audit and benchmark with Python 3.12.10. To match the playbook, install [Miniforge for Windows x86-64](https://github.com/conda-forge/miniforge/releases) at D:\Miniforge3 if Conda is missing. Run the setup in its own process from the repo root. It requires access to conda-forge, PyPI and the PyTorch CUDA 12.8 wheel index. Downloads, the environment and temporary files go on D. The torch and torchvision versions follow the [official installation matrix](https://pytorch.org/get-started/previous-versions/).

~~~powershell
powershell -NoProfile -File .\scripts\setup-env.ps1
~~~

Then in a Miniforge prompt run **conda activate D:\HERA-tools\envs\hera**. In that environment, run the checks below. The benchmark appends a row on every run. The audit and review commands recreate the local outputs. The archive is never modified.

~~~powershell
python -m pytest -q
nvidia-smi
python scripts/check_gpu.py
$archive = 'D:\Datasets\BraTS2021\BraTS2021_Training_Data.tar'
python scripts/audit_data.py $archive
python scripts/verify_audit.py
python scripts/review.py $archive --export
~~~

The audit also accepts an extracted training directory. Use --workers 2 on low-RAM systems. Each CSV row lists the five-file count, common geometry, min/max/mean of four original images, observed mask labels and voxel counts. A missing class can be valid. Corrupt files, unexpected mask codes, repeated modalities and grid disagreements fail the audit. The per-case CSV, preview, local scans and logs are excluded from Git and the portable source archive.

## Tiny Claude Code exercise

The existing label conversion was tested locally in commit 664f638. Run **claude auth status**. If signed out, start **claude** in this directory and complete sign-in. Choose plan mode first. Use a synthetic example, and keep real data out of chat.

> Read src/labels.py and tests/test_labels.py only. Plan one regression test for a raw mask [0, 1, 2, 2] that has no enhancing region. Predict the WT, TC and ET voxel counts first. Wait for approval. Then add just that test, run python -m pytest -q and explain what the assertion protects. Do not read data, logs, results or reports. Do not commit.

Check for counts 3, 1 and 0. Read the diff before committing in hera.

~~~powershell
git diff -- tests/test_labels.py
python -m pytest -q
git add -- tests/test_labels.py
git commit -m "Check region counts for a mask without enhancement"
~~~

Record what actually happened in the daily report. The requested five hours are a budget. Enter actual time separately.
