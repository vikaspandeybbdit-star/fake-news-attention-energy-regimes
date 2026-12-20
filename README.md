# When do alternatives to dense attention save GPU energy in fake news detection? Code and results

Code and result tables for the manuscript "When Do Alternatives to Dense Attention Save GPU Energy in Fake News Detection?" by Vikas Pandey, Aman Jolly, Rakesh Nayak, Jitesh R. Shinde, Ganesh Shridhar Raghtate and Sankalp Paliwal (corresponding author). The study trains long-document models (chunked BERT, Longformer, Mamba, Linformer and Performer retrofits) at 512 to 2,048 tokens, compares per-example stopping of an Energy-Based Transformer (EBT) with BERT early exit, records spike activity in a spiking transformer, runs a Hindi transfer check, and measures every model with the NVML energy counter of a 70 W Tesla T4 at batch sizes from 1 to 64 in two sessions.

## Contents

| Folder | What it holds |
|---|---|
| `p1_baseline/` | Serving configuration (`config.py`), NVML power sampler (`profile_energy.py`), BERT fine-tuning (`train.py`) and dataset scripts (`data/`), including `download_welfake.py`, which builds the deduplicated WELFake split and ISOT-clean. |
| `p3_compression/paperE/` | The experiments of the paper (see below), the analysis, the figures and the emission conversion. |
| `p3_compression/ebt/`, `snn/`, `linear_attention/`, `combined_framework/`, `revision/` | Model code reused by the paper: EBT classifier, SpikeBERT adaptation, Linformer and Performer attention, distillation plus head pruning, the EBT trainer and the v2 energy meter. |
| `p3_compression/results_paperE/tables/` | Every per-run and per-configuration table behind the figures and tables of the paper. |

Model checkpoints and raw corpora are not included.

## Environment

Python 3.10 or newer, `pip install -r requirements.txt`. Training and energy measurement need a CUDA GPU with NVML power readings; the reported numbers come from a Tesla T4 on Kaggle (power limit 70 W). The Mamba arm needs `mamba-ssm` and `causal-conv1d` built for the GPU. The spiking network needs `spikingjelly`.

## Data

All corpora are public: LIAR, ISOT, FakeNewsNet, WELFake, HinFakeNews and the Constraint@AAAI-2021 COVID-19 set.

```
python p1_baseline/data/download_liar.py
python p1_baseline/data/download_isot.py
python p1_baseline/data/download_fakenewsnet.py
python p1_baseline/data/download_welfake.py          # WELFake (deduplicated) and ISOT-clean
python p3_compression/paperE/prep_hindi.py hinfakenews
```

## Experiments

Run from `p3_compression/paperE/`, once per seed (42, 43, 44).

| Paper section | Command |
|---|---|
| Long documents (WELFake, ISOT-clean) | `python train_long.py --arm {chunkbert,longformer,mamba,linformer,performer} --dataset {welfake,isotclean} --max_len {512,1024,2048} --seed 42` |
| BERT early exit | `python train_long.py --arm earlyexit --dataset {liar,isot,fakenewsnet} --seed 42` (calls `early_exit_eval.py`) |
| EBT training | `python ../revision/run_ebt.py --dataset liar --seed 42` (Hindi: `--dataset hinfakenews --encoder bert-base-multilingual-cased`) |
| Adaptive EBT, accuracy and steps | `python pilot_ebt_convergence.py --dataset liar --t_max 8 --draws 3`, then `python ebt_valsel.py` for selection on the validation split |
| Adaptive EBT, energy | `python energy_ebt_adaptive.py --dataset liar --ckpt <checkpoint> --tag s42 [--target covid]` |
| Spike activity | `python pilot_snn_activity.py --dataset liar` |
| Energy of all models (two sessions) | `python energy_e4.py --gpu t4 --tag rep1` and `--tag rep2` |
| Controls (length-sorted batches, precision, attention kernel) and Hindi energy | `python energy_e4.py --gpu t4 --extra confound` and `--extra hindi` |
| Tables, statistics and figures | `python analysis_paperE.py`, `python robustness_paperE.py`, `python carbon_e5.py --root <results dir>`, `python figures_paperE.py` |

`analysis_paperE.py` reads the pulled run folders and writes `results_paperE/tables/`; `figures_paperE.py` draws every figure of the paper from those tables. `robustness_paperE.py` writes the TF-IDF floor, the paired bootstrap intervals, the length statistics of the energy samples and the chunk statistics. `carbon_e5.py` converts energy into emissions with the CEA CO2 baseline database version 21 (710 g/kWh, FY 2024-25) and the Ember world average (458 g/kWh).

## License

MIT, see `LICENSE`.
