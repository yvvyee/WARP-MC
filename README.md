# WARP-MC

WARP-MC (Wiener-gain, Attention-over-offsets, Rate-gated, Per-hypothesis Motion Compensation) is a learned per-hypothesis luma interpolation model that replaces the 8-tap DCTIF of VVC/H.266 in the VTM-23.8 reference software, in both the final translational motion compensation and the fractional motion estimation of the encoder. Inference is fixed point and the encoder and decoder reconstructions are bit-exact.

## Layout

| Directory | Content |
| --- | --- |
| `codec/` | VTM-23.8 modifications. `vtm-23.8_warp-mc.patch` is a unified diff against the unmodified VTM-23.8 source tree. `source/` holds the full text of every changed or added file (`NNInterp.{h,cpp}` kernel, `RefCodeMap.{h,cpp}` coding-structure map, `NNInterpCuda.{h,cu}` CUDA batch evaluator, hooks in `InterPrediction.{h,cpp}`, `InterSearch.{h,cpp}`, `EncCu.{h,cpp}`, `UnitTools.cpp`, `DeblockingFilter.cpp`, `Picture.h`, `CMakeLists.txt`). `changed_files.txt` lists them. |
| `model/` | PyTorch model (`qkv_mc.py`), fixed-point simulator (`qkv_fixed.py`), exporter to the C++ kernel format (`qkv_export.py`), training script (`nl_tile.py`), BDOF replica used in evaluation (`bdof_replica.py`), BD-rate tool (`bdrate.py`), All/Low/High-QP BD-rate over the 2-second protocol (`bd_c2s.py`), the manuscript table generator for one class (`mk_results_tex.py`), and the generator for the table over several classes (`mk_results_all_tex.py`). |
| `kernel_tests/` | Bit-exactness tests for the C++ kernel: `nninterp_test_cls.cpp` (512 reference records), `nninterp_tile_test.cpp` (tile rows against the simulator output), `fuzz.cpp` (fast path against the scalar reference). |
| `export/` | Exported fixed-point models: `export_tile_c16` (16-channel L7, 13,914 parameters) and `export_tile_s0` (32-channel L7). Each directory has `manifest.txt` and little-endian `.bin` arrays. |
| `checkpoints/` | Training checkpoints of the two exported models (seed 0). |
| `scripts/` | Encoding runs: reduced CTC class D (`server19/`), 2-second CTC protocol (`server147/`), training launchers (`train/`), source interpolation error (`analysis/`). |
| `data/` | Composition of the training and test data: bitstream lists, tile dump manifest with record counts, and the scripts that produce the dumps. |
| `oracle/` | VTM-11.0 modifications for the measurements of the bound: least-squares oracle in the encoder (`InterpOracle`) and the record writer in the decoder (`DecPatchDump`), with the run scripts and the nonlinear oracle (`scripts/`). |
| `theory/` | One-dimensional multihypothesis prediction error model with folding (`mcp1d.py`) and the scripts that evaluate the nested filter sets (`run1d_b.py` uni-prediction, `run1d_c.py` bi-prediction, `run1d_d.py` phase-difference dependence). |
| `results/` | Measured data of the 2-second protocol for CTC classes B, C, and D: encoder summary lines, decoding and encoding times, block statistics, and source interpolation error. |

## GPU path and screening with the linear prediction

`codec/source/Lib/CommonLib/NNInterpCuda.{h,cu}` is a CUDA batch evaluator that is bit-exact with the scalar reference in both the full and the linear-only mode. Build with `-DNNI_CUDA=ON` (CMake option in `source/Lib/CommonLib/CMakeLists.txt`, CUDA architectures 80 and 120) and enable at run time with `VTM_NNINTERP_GPU=1` and `VTM_NNINTERP_GPU_DEV=<device>`. Several processes sharing one GPU need the MPS daemon. `kernel_tests/gpu/gpu_test.cpp` checks the GPU path against the tile reference and the scalar reference and measures throughput per batch size. `scripts/server147/c2s_run_gpu.sh` runs the 2-second protocol with a mix of GPU and CPU processes, and `c2s_run_gpu_proxy.sh` is the same run with the screening evaluation below. `c2s_post2.sh` cross-decodes the GPU bitstreams with the CPU decoder and measures DecT and EncT with the CPU implementation, one thread per process. `chain_B.sh` serializes the class B pipeline after the class C run (post-processing of C, model run of B, post-processing of B). `chain_B2.sh` replaces it when the GPU jobs of class B are started early with `ONLY=G`, and starts the CPU jobs (`ONLY=C`) and the post-processing of B afterwards. The `chain_A*.sh` scripts and `c2s_run_gpu_proxy_A.sh` run the same protocol on classes A1 and A2, which are not part of the reported results. `chain_A_v5.sh` is the current one, and it runs the post-processing with `SKIP_ENCT=1`, so that EncT is taken from the run that produced the bitstreams. `blockstat_run.sh` decodes the anchor and test bitstreams with decoders built with tracing enabled (trace rule `D_BLOCK_STATISTICS_CODED`). `collect_c2s.sh` gathers the encoder summary lines of the anchor and a model run into the input format of `model/bd_c2s.py` and `model/mk_results_tex.py`.

`VTM_NNINTERP_PROXY=1` makes the screening stages of the encoder search (fractional ME refinement, AMVP screening, first merge stage) evaluate only the linear stages L1 to L6 of the model. The candidates that reach the rate-distortion pass are predicted again with the full model, and the decoder is unchanged. The 2-second protocol results use this setting. The CPU and GPU paths produce identical bitstreams with and without it (32-frame LDB BQSquare QP 32: MD5 6b87fbac… with, cffebf51… without).

## Build

Apply the patch to a clean VTM-23.8 tree (or copy the files in `codec/source/` over it) and build with OpenMP:

```
cmake .. -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS=-fopenmp
make -j EncoderApp DecoderApp
```

The kernel is selected at run time through environment variables. `VTM_NNINTERP_DIR` points to an export directory and enables the model. `VTM_NNINTERP_THREADS` sets the number of tile threads per process. `VTM_NNINTERP_CACHE` sets the tile cache capacity (0 disables it). `VTM_NNINTERP_GEOBCW=0` restores the scope without geometric partitioning and non-default BCW blocks. `VTM_NNINTERP_PROF=1` prints the model time split between motion estimation and motion compensation. `NNI_SIMD` caps the SIMD level (0 scalar, 1 AVX2, 2 AVX2 with AVX-VNNI, 3 AVX-512 VNNI) and `NNI_VERBOSE=1` prints the selected path.

Encoder and decoder must use the same export directory. The decoder reconstruction is compared with the encoder reconstruction in the run scripts.

## Kernel tests

```
g++ -O3 -std=c++17 -msse4.1 -fopenmp -I<VTM>/source/Lib/CommonLib kernel_tests/nninterp_tile_test.cpp codec/source/Lib/CommonLib/NNInterp.cpp -o tile_test
./tile_test export/export_tile_c16 tile.dmp tile_ref.i32      # expects all rows exact
./fuzz export/export_tile_c16 3000 0                            # expects mismatches 0
NNI_LINEAR=1 ./fuzz export/export_tile_c16 3000 0               # linear-only mode against the y_lin of the reference
```

The reference files are produced by `model/qkv_fixed.py --tile <ckpt> <tile.dmp> <export_dir> <ref.i32> --f64`. The tile dump files (`*.dmp`) are written by the instrumented VTM-11.0 decoder in `oracle/` (see Data). `kernel_tests/nninterp_dumpref.cpp` reads an existing tile dump, runs the C++ kernel on each hypothesis, and writes the output in the format of the `VTM_NNINTERP_DBG` trace of the VTM hook.

## Model export

```
CUDA_VISIBLE_DEVICES= python model/qkv_export.py checkpoints/net_TILE_s0_c16_d5_nd2.pt <calib.dmp> export/export_tile_c16
```

The channel count of L7 is read from the checkpoint. The calibration dump sets the per-layer activation scales.

## Training

`model/nl_tile.py` reads tile dump files (`TRAIN_GLOB`, `TEST_GLOB`, by default `$WARPMC_RUNS/bvi_orig/dump_tile/*.dmp` and `$WARPMC_RUNS/ctc23/dump_tile/*.dmp`) and takes its settings from environment variables (`CH`, `DEPTH`, `ND`, `STEP`, `FILT`, `SEED`, `EPOCHS`, `PATIENCE`, `BS`, `LR`, `TRAIN_PIX`, `STRATA_W`, `OUTDIR`). `scripts/train/runvar.sh CH DEPTH SEED GPU` launches one run. The training set is limited to `TRAIN_PIX` output samples (10^8 by default), and the validation set is the 10 % of the BVI-DVC contents selected by a checksum of the content name.

## Data

The bitstreams and dump files are not stored in this repository (141 GB together on the run server). The files in `data/` describe their composition and how to produce them from BVI-DVC and the CTC sequences.

| File | Content |
| --- | --- |
| `data/bvi_dvc_bitstreams.txt` | 672 training bitstreams: 168 BVI-DVC source sequences at QPs 22, 27, 32, and 37, coded with the VTM-23.8 RA configuration for 33 frames. The sources are 24 sequences of 1920x1088, 48 of 960x544, and 96 of 480x272. |
| `data/ctc_bitstreams.txt` | 76 test bitstreams of the CTC at QPs 22, 27, 32, and 37. Classes A (6 sequences) and B (5 sequences) are full-length VTM-23.8 RA bitstreams, and classes C and D (4 sequences each) are coded with the VTM-23.8 RA configuration for 33 frames. |
| `data/tile_dump_manifest.tsv` | One row per tile dump file (748 files): set, file name, source YUV, input bit depth, denominator of the PU sampling rate, and number of records. The BVI-DVC dumps hold 596,679 records and the CTC dumps hold 429,539 records. |

The PU sampling rate by hash is 1/256 for the 1920x1088 BVI-DVC sources, 1/64 for 960x544, and 1/16 for 480x272. For the CTC it is 1/1024 for class A, 1/256 for class B, and 1/16 for classes C and D. Every tile of a sampled PU is kept.

A tile record has 4640 int16 values: a 32-value header (stratum, QP, POC, PU position and size, tile offset and size, fractional MV parts and grid offsets per hypothesis, AMVR index, merge flag, POC distances, number of hypotheses), two 32x32 integer reference windows, two 32x32 coding-structure map windows, the 16x16 original, and the 16x16 VTM prediction including BDOF. A block-level record has 1936 int16 values for a 4x4 block. The record layouts are defined in `oracle/source/Lib/DecoderLib/DecPatchDump.{h,cpp}`.

`data/scripts/bvi_job.sh` codes one BVI-DVC source and dumps it, and `data/scripts/ctc_job.sh` does the same for one CTC entry. `data/scripts/redump_tile.sh` writes the tile records of one bitstream (`VTM_DUMP_TILE=1`), `redump_tile_run.sh` runs it over all 748 bitstreams, and `redump_cm.sh` writes the block-level records with the coding-structure map (`VTM_DUMP_CODEMAP=1`). The decoder reads `VTM_DUMP_OUT` (output file), `VTM_DUMP_ORIG` (source YUV), `VTM_DUMP_INBD` (bit depth of the source), and `VTM_DUMP_RATE` (denominator of the sampling rate).

## Measurements of the bound

`oracle/vtm-11.0_oracle.patch` is a unified diff against the unmodified VTM-11.0 source tree, and `oracle/source/` holds the full text of the changed and added files listed in `oracle/changed_files.txt`.

The linear oracle accumulates least-squares statistics in the encoder when `VTM_ORACLE_OUT` is set (`VTM_ORACLE_LAM` ridge weight, `VTM_ORACLE_MINPER` minimum samples per class). `oracle/scripts/oracle_run1.sh` codes one sequence and QP (RA, 33 frames) from `oracle_sequences.txt`, and `oracle_eval.sh` merges the statistics files and prints the cross-validated SSE of the filter sets A to D relative to the DCTIF prediction (`VTM_ORACLE_EVAL`).

The nonlinear oracle reads block records written by `oracle_dump1.sh` (sampling rate 1/16). `oracle/scripts/nl_oracle.py` fits the per-class linear filter and the CNN with two-fold cross-validation for the RA and LDB bitstreams, `nl_oracle_ldp.py` is the variant used for the LDP bitstreams, and `nl_ref.py` separates the phase-independent share on uni-prediction.

## Results

`results/results_class{B,C,D}_2s_raw.txt` hold the encoder summary lines of the anchor and the test encoder (input of `model/bd_c2s.py` and `model/mk_results_all_tex.py`). `dect_class*_2s.csv` and `enct_class*_2s.csv` hold the decoder and encoder user times. `blockstat_BCD_2s.txt` holds the block statistics of the anchor and test bitstreams collected by `scripts/server147/blockstat_run.sh` and aggregated by `blockstat_agg.py` and `blockstat_table.py`. `source_interp_error_BCD.txt` holds the output of `scripts/analysis/source_interp_error.py`.

## Paths

The run scripts take their locations from environment variables and stop when one is not set. `WARPMC_DEV` is the work root that holds the VTM trees and the run directories, `WARPMC_CTC` is the CTC directory, `WARPMC_BVI` is the directory of the BVI-DVC source files, `WARPMC_RUNS` is the directory of the dump sets used by `model/nl_tile.py`, `WARPMC_SSH` holds the ssh options and host used by `collect_c2s.sh`, and `VTM_TREE` is the patched VTM-23.8 tree used by `kernel_tests/gpu/build.sh`. The results in `results/` were produced by the same scripts with fixed paths.

## License

The VTM modifications follow the license of the VTM software (BSD 3-Clause, JVET). The remaining code is released under the same terms.
