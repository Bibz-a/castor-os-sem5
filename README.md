# When Should Deep Learning Jobs Share a GPU?
### A reproduction and extension of Castor — CS311 Operating Systems Project (GIKI)

| Name | Reg. no. |
|---|---|
| Atta Ur Rahman | 2024122 |
| Maimoona Saboor | 2024270 |
| Talal Iqbal | 2024476 |
| Labiba Ahmed | 2024260 |
| Fatima Ameer | 2024908 |

**Paper reproduced:** *Castor: Optimizing Deep Learning Job Scheduling in Multi-Tenant GPU Clusters via Intelligent Colocation* (IEEE Transactions on Cloud Computing, 2026).

---

## In one paragraph

On a shared GPU cluster, training jobs wait in a queue for GPUs. Castor lets a waiting job **share** a busy GPU when that is predicted to lower the average job completion time (JCT). It combines shortest-job-first ordering, gradient accumulation (so two jobs fit in memory), an XGBoost model that predicts how much two jobs slow each other down, and a theorem that says when sharing beats waiting. We rebuilt this pipeline: we measured real slowdowns on Kaggle T4 GPUs, replayed the real Microsoft Philly and SenseTime Venus job traces in a cluster simulator, and compared Castor with seven other schedulers. We then added three studies of our own. **Main result:** Castor wins at 32 GPUs, as the paper reports, but loses to plain SJF at 128 GPUs. Sharing less closes the gap.

---

## Folder contents

```
proj/
├── README.md                     ← this file
├── requirements.txt              ← Python packages
├── code_notebooks/
│   ├── final-castor-v4-1.ipynb   ← full notebook (~1 h on Kaggle, measures the GPUs live)
│   ├── demo_version.ipynb        ← live-demo notebook (same code, a few minutes)
│   └── castor-demo-data.zip      ← data for the demo: traces, GPU profile, full-run results
├── results/                      ← raw output of the full Kaggle run
│   ├── tables/                   ← 38 CSV files
│   ├── figures/                  ← the notebook's figures (PDF)
│   └── profiling/                ← cached GPU measurements (JSON) and the profiling scripts
├── presentation/
│   └── Final Presentation  OS Project.pdf
└── report/
    ├── OS Project Report.pdf
    └── make_figures.py           ← redraws the report's figures from results/
```

Inside `castor-demo-data.zip`:

| Folder | Contents |
|---|---|
| `traces/philly/cluster_job_log` | Microsoft Philly job trace |
| `traces/Venus/cluster_log.csv` | SenseTime Helios-Venus job trace |
| `profiling/castor_profile_cache.json` | Our saved GPU measurements (14 models, 224 co-location pairs) |
| `full_run/figures`, `full_run/tables` | Every figure (PDF) and table (CSV) from the full 1-hour run |

---

## How to run

### Build: set up the environment

Kaggle and Colab already have everything except the packages the notebooks install themselves, so you can go straight to option A or B. To work on your own computer (Python 3.10 or newer):

```
git clone https://github.com/Bibz-a/castor-os-sem5.git
cd castor-os-sem5
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

To get exactly the version described in the report, run `git checkout v1.0` after cloning.

To redraw the report's figures from the raw results (no GPU needed, under a minute):

```
python report/make_figures.py
```

The PDFs are written to `report/latex/figures/`.

### Option A: live demo (a few minutes)
1. Open `code_notebooks/demo_version.ipynb` in **Google Colab** or **Kaggle**, with a GPU runtime if available.
2. Run the first cell. It shows a **Choose files** button: upload `castor-demo-data.zip`, and it unzips automatically. On Kaggle you can attach the zip as a dataset instead.
3. **Run all.** No internet is needed.

The demo **reuses the saved GPU measurements** instead of profiling for 49 minutes. Everything else runs live with the same seeds as the full run: the predictor, the Theorem 1 check, all schedulers, the 32- and 128-GPU experiments, the ablations and N1. Slow sweeps (Fig. 16, N2, N3) are loaded from the full run. Section **15b** shows a dashboard comparing the live numbers with the full run and the paper.

To make it even faster, set `DEMO_FULL_SEEDS = False` (3 / 2 seeds instead of 10 / 6).

### Option B: full run (about 1 hour)
1. Open `code_notebooks/final-castor-v4-1.ipynb` on **Kaggle** with **GPU T4 ×2** and **Internet on**.
2. **Run all.** It downloads the traces, profiles the GPUs (~49 min), runs every experiment and writes `castor_results.zip`.

Re-profiling gives slightly different measurements each time, so the numbers will shift a little from those below.

**Main libraries:** NumPy, pandas, Matplotlib, SciPy, scikit-learn, XGBoost, PyTorch (profiling only), NVML (GPU counters).

---

## Method

| Step | What we did |
|---|---|
| **1. Profile on real GPUs** | Ran 14 deep-learning models on a Kaggle Tesla T4: alone at 4 batch sizes (compute time and memory), all-reduce across 2 GPUs (communication time), and in pairs with both **time slicing** and **NVIDIA MPS** (slowdown ξ). 112 + 112 pairs. Suspicious values above 3 were re-measured, and MPS outliers above 6 were dropped. |
| **2. Fit the paper's time model** | `t_comp = a + β·b` (Eq. 1), `t_comm = α + β′·M` (Eq. 2) and the gradient-accumulation step time `t_iter` (Eq. 3). Compute was scaled to the paper's A6000 (÷7.59) and communication to 200 Gbit/s InfiniBand. |
| **3. Predict slowdowns** | XGBoost on hardware indicators of both jobs, split by model pair, with grouped 5-fold cross-validation. |
| **4. Check Theorem 1** | On 3,000 random job pairs, the best start time for the second job is always "now" or "when the first job ends". |
| **5. Simulate clusters** | An event-driven simulator of **32 GPUs** (4 × 8, the paper's testbed) and **128 GPUs** (16 × 8, the paper's simulation), replaying real Philly and Venus arrivals and durations. 10 seeds at 32 GPUs, 6 at 128. The load is calibrated with FIFO only. |
| **6. Compare schedulers** | FIFO, SJF, SSF, Tiresias, Pollux (simplified), Lucid (simplified, threshold tuned on separate seeds), SJF-FFS and **Castor (SJF-BSBF)**. |
| **7. Our three studies** | N1 prediction error, N2 aging, N3 selective sharing (below). |

All comparisons use **paired 95% confidence intervals** over seeds. Every tuned parameter is chosen on **separate tuning seeds (100–102)**.

---

## Key results (full Kaggle run)

### Reproduction: average JCT

| Setting | SJF | Castor | Castor vs SJF | Paper |
|---|---|---|---|---|
| Philly, 32 GPUs | 187.7 s | **130.2 s** | **−24.9%** (per-seed mean) | Castor best ✔ |
| Venus, 32 GPUs | 128.2 s | **84.9 s** | **−26.2%** | Castor best ✔ |
| Philly, 128 GPUs | **5.89 h** | 6.64 h | +12.7% worse | Castor best ✘ |
| Venus, 128 GPUs | **3.74 h** | 5.06 h | +35% worse | Castor best ✘ |

At 128 GPUs Castor still **queues less** than SJF (Philly 1.95 h vs 2.44 h), but shared jobs run so much slower that they finish later.

**Why it fails at 128 GPUs:** sharing only pays off when the slowdown is below about **1.5×**, while our typical measured MPS slowdown on the T4 is **about 2.0×** (median 2.04). Castor's rule compares only the two jobs involved, so it ignores the delay that a slowed job causes for everyone waiting behind it. At 128 GPUs it shares 42% (Philly) and 72% (Venus) of jobs.

### Other findings

| Item | Ours | Paper |
|---|---|---|
| Theorem 1 holds | 100% of 3,000 pairs | proof |
| Predictor RMSE, MPS (test) | 0.53 / 0.44 | 0.06 / 0.07 |
| Same share/wait decision as measured ξ | 95% (MPS), 100% (time slicing) | — |
| MPS worse than time slicing | 61% of pairs | MPS better |
| Castor without MPS (relative JCT) | 0.96 / 0.89 (slightly better) | 1.04 / 1.81 |
| Max BERT slowdown cut by MPS | 35% | 43% |

### Our studies (128 GPUs)

| Study | Question | Result |
|---|---|---|
| **N1: prediction error** | How accurate must the slowdown predictor be? | Underestimating every slowdown by 40% makes JCT **33% longer** (Philly). Random ±40% error costs ~10% (not significant). Even **perfect predictions** leave Castor **27% behind SJF** on Venus, so the predictor isn't the main problem. |
| **N2: aging** | Can we stop SJF starving long jobs? | Old jobs get priority, a GPU reservation and backfilling. Philly: **max wait −34.8%**, mean JCT +15.1%. Venus: max wait **+31.8%**, because reservations can push the delay onto another large job. |
| **N3: selective sharing** | Can Castor share more carefully? | A safety margin γ plus a queue cost λ, tuned jointly. Picks: Philly γ = 0.5, λ = 2; Venus γ = 1, λ = 0. **−9.8% (Philly) and −25.3% (Venus) vs plain Castor**, reaching SJF's level, mostly by sharing far less (shared starts 41.7% → 5.1% and 71.6% → 0%). It held across four loads without retuning. |

**Conclusion:** GPU sharing is worth it only when the queueing time saved outweighs the slower execution. With the slowdowns we measured on T4 GPUs, that's true on a small cluster but not on a large, busy one, where the best policy is to share rarely or not at all.

---

## Limitations

- **No real cluster:** the 32- and 128-GPU results are simulated. We only ran a noise-robustness check (4% noise), not a validation against hardware.
- **T4, not A6000:** slowdowns were measured on a smaller 16 GB GPU and are probably higher than on the paper's hardware. Only times were scaled, not slowdown ratios.
- **Simplified baselines:** Pollux and Lucid are our own simplified versions.
- **Limited profiling budget:** about 112 pairs per sharing mode, against a 150 target. XGBoost fills in the unmeasured pairs.
- **Stand-in hardware counters:** DCGM isn't available on Kaggle, so the predictor uses NVML, FLOP and PCIe counters instead.
- **Random models:** the traces don't record which model each job trains, so models are assigned randomly from the paper's list, as the paper does.

---

## Key terms

| Term | Meaning |
|---|---|
| **JCT** | Job completion time = queueing time + execution time |
| **Makespan** | First arrival to last finish |
| **ξ (slowdown / interference ratio)** | Shared step time ÷ solo step time |
| **Time slicing** | Jobs take turns on the GPU (default) |
| **MPS** | NVIDIA Multi-Process Service: jobs run on the GPU at the same time |
| **Gradient accumulation** | Splitting a batch into sub-batches to save memory, with the same training result |
| **All-reduce** | Averaging gradients across the GPUs of a multi-GPU job after each step |
| **SJF-BSBF** | Castor's scheduler: Shortest Job First + Best Sub-Batch First |
| **RHO** | Load factor that compresses trace arrivals so the cluster is busy |

See the report (`report/OS Project Report.pdf`) for the full write-up and the presentation for the summary slides.

---

## Raw results

Every number in the report comes from `results/tables/`. The most useful files:

| File | Contents |
|---|---|
| `table04_physical_makespan_jct.csv` | 32-GPU makespan and mean JCT, ours and the paper's |
| `table05_sim_philly_large_small.csv`, `table06_sim_venus_large_small.csv` | 128-GPU JCT and queue time |
| `table_profile_pair_slowdowns.csv` | Every measured co-location slowdown |
| `table_novelty1_robustness_curve.csv` | Study 1, prediction error |
| `table_novelty2_aging_starvation.csv` | Study 2, aging |
| `table_novelty3_*.csv`, `table_novelty3c_scale_check_128gpu.csv` | Study 3, selective sharing and load sweep |
| `table_data_provenance.csv` | What was measured, taken from real traces, simulated or assumed |

## Version and citation

The report describes release **v1.0** of this repository. Cite it as:

> A. Ur Rahman, M. Saboor, T. Iqbal, L. Ahmed, and F. Ameer, "castor-os-sem5: A reproduction and extension of Castor," GitHub repository, release v1.0, 2026. https://github.com/Bibz-a/castor-os-sem5
