# Reproducible CUB-200 classification on CPU

This portfolio extends a bird-classification coursework project with a reproducible PyTorch experiment pipeline. It follows the work from historical baselines and CPU profiling through a seven-arm optimizer screen, a frozen full-data run, and one official evaluation of the selected checkpoint.

**Final result.** The selected epoch-15 Adam checkpoint scored **17.632% top-1 (210/1,191)** on the course validation set. Its internal validation accuracy was **17.394% (275/1,581)**.

## Experiment lifecycle

| Stage | Evidence |
| --- | --- |
| Original coursework | Ten-class SVM and 200-class CNN baselines, preserved as historical results |
| Engineering and pilots | YAML configuration, deterministic CPU execution, profiling, checkpoint recovery, and local MLflow |
| Controlled screen | Seven arms, one seed, 400 training images, 50 updates per arm. Adam at LR 0.01 led top-1 with 16/1,581 correct |
| Frozen full-data Adam | LR 0.001, zero decay, 9,012 training images, 15 epochs and 8,460 updates. Epoch 15 selected from internal metrics |
| Official course validation | One separately authorized evaluation of the frozen checkpoint |

| Selected epoch-15 result | Internal | Official course |
| --- | ---: | ---: |
| Correct / total | 275 / 1,581 | 210 / 1,191 |
| Top-1 accuracy | 17.394% | 17.632% |
| Mean cross-entropy | 3.627109 | 3.584577 |
| Macro precision / recall / F1 | — | 17.929% / 17.567% / 14.890% |

Internal validation comes from the course training directory and drives scheduling, screening, and checkpoint selection. The 1,191 course validation JPEGs are held out for the final measurement. This is the supplied course split. The official result is 0.238 percentage points higher than the internal result on different images. The seven-arm screen and full-data run used different training budgets and shared 1,580 of 1,581 internal validation paths. The one-seed comparisons are descriptive.

See the [experiment record](docs/experiments.md) for the full screening table and limitations.

### Dataset attribution

The images come from Caltech-UCSD Birds-200-2011 (CUB-200-2011). The reported results use the course-provided split, which differs from the published benchmark split. Dataset images and annotations are obtained separately. [Caltech dataset page](https://www.vision.caltech.edu/datasets/cub_200_2011/)

Catherine Wah, Steve Branson, Peter Welinder, Pietro Perona, and Serge Belongie (2011). *The Caltech-UCSD Birds-200-2011 Dataset*. California Institute of Technology, technical report CNS-TR-2011-001. [Original technical report](https://authors.library.caltech.edu/records/cvm3y-5hh21)

### Historical coursework

| Original experiment | Course validation top-1 |
| --- | ---: |
| 15-epoch AdamW CNN | 18.14% (216 / 1,191) |
| CNN continuation through epoch 30 | 30.31% (361 / 1,191) |

The course continuation restarted AdamW moments and reseeded the run. The results describe a separate training procedure and budget. The original coursework also included a ten-class SVM.

## Architecture and engineering

BirdCNN consumes 96 × 96 RGB images. Four convolutional blocks use batch normalization and ReLU, with max pooling after the first three. Global average pooling, dropout (0.4), and a linear layer produce 200 logits from 353,640 trainable parameters.

~~~mermaid
flowchart LR
    A[96 × 96 RGB] --> B[Conv blocks 32, 64, 128]
    B --> C[Conv block 192]
    C --> D[Global average pooling]
    D --> E[Dropout and linear classifier]
    E --> F[200 logits]
~~~

~~~mermaid
flowchart LR
    A[Course training JPEGs] --> B[Pinned split and image hashes]
    B --> C[Train BirdCNN]
    B --> D[Internal validation]
    C --> D
    D --> E[Loss-based LR scheduler]
    E --> C
    D --> F[Accuracy-first checkpoint selection]
    F --> G[One official evaluation]
    H[Course validation JPEGs] --> G
    D --> I[Local MLflow]
    F --> I
~~~

The trainer commits each epoch atomically to the latest checkpoint. That checkpoint stores model and optimizer tensors, scheduler state, progress, RNG streams, and the selected state. The run records ordered split membership and class labels, fingerprints the image bytes, and saves loader RNG state to reproduce shuffling on recovery. MLflow uses local SQLite and exports run parameters, epoch metrics, configuration, manifest, and the best checkpoint. CPU profiling records loader, forward, backward, and optimizer timings separately. 

## Setup and verification

Use Python 3.14. From the repository root in Windows PowerShell:

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install --no-cache-dir -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m ruff check --no-cache --select E4,E7,E9,F src/cub_pipeline tests
.\.venv\Scripts\python.exe -m ruff format --check --no-cache src/cub_pipeline tests
.\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider tests
~~~

The synthetic tests need no course files. On POSIX systems, use the virtual environment's bin/python and a PyTorch wheel for the platform. See the [CPU CI workflow](.github/workflows/ci.yml).

The synthetic suite runs from a fresh clone. The example YAML files are available under configs/. Running a real experiment requires obtaining the course JPEGs through an authorized source. The reviewed split manifest and course data remain with the local experiment archive. This package reproduces the pipeline checks and documents the recorded final result. CLI help gives the available flags without running an experiment:

~~~powershell
.\.venv\Scripts\python.exe -B -m src.cub_pipeline.train --help
.\.venv\Scripts\python.exe -B -m src.cub_pipeline.evaluate --help
.\.venv\Scripts\python.exe -B -m src.cub_pipeline.tracking --help
.\.venv\Scripts\python.exe -B -m src.cub_pipeline.profiling --help
~~~

## Repository map

| Path | Contents |
| --- | --- |
| src/cub_pipeline/ | Configuration, data checks, training, checkpointing, tracking, evaluation, profiling |
| src/cnn_model.py and src/task2_dataset.py | Shared BirdCNN and image preprocessing |
| configs/ | Example baseline and optimizer YAML |
| tests/ | Synthetic tests for split integrity, recovery, logging, and regression behavior |
| docs/ | Aggregate experiment results, interview preparation, and lint inventory |

[Interview Q&A](docs/interview.md) | [Broader Ruff inventory](docs/lint-findings.md)
