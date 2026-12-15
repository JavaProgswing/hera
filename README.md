# HERA-Net · Day 1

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

Use BraTS2021_00002 and BraTS2021_01433 for the other sessions. The Slicer launcher has not been tested in Slicer.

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
