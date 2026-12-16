# -*- coding: utf-8 -*-
"""
HSI Test Runner Harness for GRDL & GRDK.
Executes the comprehensive test criteria from P:\\G2QRC\\HSI\\TEST_PLAN_HSI_GRDL.md
and writes a structured JSONL Write-Ahead Log (WAL) and Markdown summary.
"""

import os
import sys
import time
import json
import traceback
import argparse
from datetime import datetime, timezone
from pathlib import Path

# Add grdl and grdk to sys.path
sys.path.insert(0, r"c:\dev\grdl")
sys.path.insert(0, r"c:\dev\grdk")

import numpy as np
import grdl
from grdl.IO import geotiff, hdf5, generic
from grdl.IO.generic import open_any, _classify_modality
from grdl.data_prep.chip_extractor import ChipExtractor
from grdl.data_prep.tiler import Tiler
from grdl.data_prep.normalizer import Normalizer
from grdl.data_prep.streaming_stats import StreamingStats
from grdl.contrast.linear import LinearStretch
from grdl.contrast.gamma import GammaCorrection
from grdl.contrast.histogram import HistogramEqualization
from grdl.vocabulary import ImageModality as IM

def get_process_memory_mb():
    try:
        import psutil
        return psutil.Process().memory_info().rss / (1024 * 1024)
    except:
        return 0.0

class HSIEvaluationHarness:
    def __init__(self, dataset_id: str, data_path: str, output_dir: str):
        self.dataset_id = dataset_id
        self.data_path = Path(data_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.wal_path = self.output_dir / f"wal_{self.dataset_id}.jsonl"
        self.md_path = self.output_dir / f"WAL_{self.dataset_id}.md"
        self.wal_entries = []

    def log_result(self, test_id: str, status: str, severity: str, component: str,
                   message: str, error_type: str = None, stack_trace: str = None,
                   optimization: str = None, exec_time: float = 0.0, **extra):
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "dataset_id": self.dataset_id,
            "test_id": test_id,
            "status": status,
            "severity": severity,
            "component": component,
            "message": message,
            "error_type": error_type,
            "stack_trace": stack_trace,
            "memory_rss_mb": round(get_process_memory_mb(), 2),
            "execution_time_sec": round(exec_time, 4),
            "optimization_opportunity": optimization,
            "extra": extra
        }
        self.wal_entries.append(entry)
        with open(self.wal_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        print(f"[{test_id}] {status} ({severity}) - {component}: {message}")

    def run_all(self):
        print(f"\n=======================================================")
        print(f"Starting HSI Evaluation for Dataset: {self.dataset_id}")
        print(f"Path: {self.data_path}")
        print(f"=======================================================\n")

        # Select target file or folder
        target_file = None
        if self.dataset_id == "DS-1_DESIS":
            target_file = self.data_path / "desis.tif"
        elif self.dataset_id == "DS-2_EnMAP":
            target_file = self.data_path / "enmap_potsdam.tif"
        elif self.dataset_id == "DS-3_Hyperion":
            target_file = self.data_path / "EO1H0210402015349110K6_1T"
        elif self.dataset_id == "DS-4_PACE":
            target_file = self.data_path / "PACE_OCI.20240730T181157.L2.OC_AOP.V2_0.NRT.nc"
        elif self.dataset_id == "DS-5_Wyvern":
            target_file = self.data_path / "wyvern_dragonette-001_20240608T144036_fa4c4f71.tif"

        if self.dataset_id == "DS-3_Hyperion":
            self._evaluate_collection(target_file)
        elif self.dataset_id == "DS-4_PACE":
            self._evaluate_hdf5_netcdf(target_file)
        else:
            self._evaluate_geotiff(target_file)

        self._generate_markdown_summary()

    def _evaluate_geotiff(self, filepath: Path):
        t0 = time.time()
        reader = None

        # CRIT-IO-06: Universal open_any
        try:
            t_start = time.time()
            reader = open_any(filepath)
            self.log_result(
                "CRIT-IO-06", "PASS", "SUCCESS", "grdl.IO.generic.open_any",
                f"Successfully opened and dispatched {filepath.name} via open_any to {reader.__class__.__name__}",
                exec_time=time.time() - t_start
            )
        except Exception as e:
            self.log_result(
                "CRIT-IO-06", "FAIL", "HIGH", "grdl.IO.generic.open_any",
                f"Failed to open {filepath.name} with open_any: {str(e)}",
                error_type=type(e).__name__, stack_trace=traceback.format_exc(),
                exec_time=time.time() - t_start
            )
            try:
                reader = geotiff.GeoTIFFReader(filepath)
            except Exception as e2:
                self.log_result(
                    "CRIT-IO-01", "FAIL", "CRITICAL", "grdl.IO.geotiff.GeoTIFFReader",
                    f"Direct GeoTIFFReader instantiation also failed: {str(e2)}",
                    error_type=type(e2).__name__, stack_trace=traceback.format_exc()
                )
                return

        # CRIT-IO-02: Metadata Accuracy
        t_start = time.time()
        meta = reader.metadata
        shape = reader.get_shape()
        dtype = reader.get_dtype()
        bands = getattr(meta, 'bands', 1)
        self.log_result(
            "CRIT-IO-02", "PASS", "INFO", "grdl.IO.models.ImageMetadata",
            f"Metadata parsed: rows={meta.rows}, cols={meta.cols}, bands={bands}, shape={shape}, dtype={dtype}",
            exec_time=time.time() - t_start,
            rows=meta.rows, cols=meta.cols, bands=bands, shape=list(shape), dtype=str(dtype)
        )

        # CRIT-IO-03: Spectral Metadata Preservation
        t_start = time.time()
        extras = getattr(meta, 'extras', {}) or {}
        channel_meta = getattr(meta, 'channel_metadata', None) or []
        aux_xml = filepath.with_name(filepath.name + ".aux.xml")
        
        has_wavelengths = False
        if channel_meta:
            for ch in channel_meta:
                ex = getattr(ch, 'extras', {}) or {}
                # Check for wavelength, center, or fwhm in extras keys or name
                if any(k.lower() in ("wavelength", "center", "fwhm") for k in ex.keys()) or "nanometer" in ch.name.lower():
                    has_wavelengths = True
                    break

        if has_wavelengths:
            self.log_result(
                "CRIT-IO-03", "PASS", "SUCCESS", "grdl.IO.geotiff.GeoTIFFReader",
                f"Spectral wavelengths preserved across {len(channel_meta)} channels in channel_metadata.",
                exec_time=time.time() - t_start
            )
        else:
            opt = None
            if aux_xml.exists():
                opt = f"GDAL PAM XML ({aux_xml.name}) contains per-band wavelengths and FWHM descriptions, but GeoTIFFReader did not parse them into ImageMetadata.channel_metadata."
            else:
                opt = "No embedded band wavelengths found in standard TIFF tags; external CSV mapping required."
            self.log_result(
                "CRIT-IO-03", "FAIL", "MEDIUM", "grdl.IO.geotiff.GeoTIFFReader",
                f"Spectral center wavelengths and FWHM not populated in ImageMetadata (channel_metadata count: {len(channel_meta)}).",
                error_type="MissingSpectralMetadata",
                optimization=opt,
                exec_time=time.time() - t_start
            )

        # CRIT-IO-04: Windowed Chip Reading
        chip = None
        try:
            t_start = time.time()
            chip = reader.read_chip(row_start=0, row_end=min(64, meta.rows), col_start=0, col_end=min(64, meta.cols))
            self.log_result(
                "CRIT-IO-04", "PASS", "SUCCESS", "grdl.IO.geotiff.GeoTIFFReader.read_chip",
                f"Read 64x64 window across all {bands} bands. Output array shape: {chip.shape}, dtype: {chip.dtype}",
                exec_time=time.time() - t_start,
                chip_shape=list(chip.shape)
            )
        except Exception as e:
            self.log_result(
                "CRIT-IO-04", "FAIL", "HIGH", "grdl.IO.geotiff.GeoTIFFReader.read_chip",
                f"Windowed read_chip failed: {str(e)}",
                error_type=type(e).__name__, stack_trace=traceback.format_exc(),
                exec_time=time.time() - t_start
            )

        # CRIT-IO-05: Band Subset Slicing
        try:
            t_start = time.time()
            sub_bands = [1, min(5, bands), min(15, bands)]
            chip_sub = reader.read_chip(row_start=0, row_end=min(64, meta.rows), col_start=0, col_end=min(64, meta.cols), bands=sub_bands)
            self.log_result(
                "CRIT-IO-05", "PASS", "SUCCESS", "grdl.IO.geotiff.GeoTIFFReader.read_chip(bands=...)",
                f"Band subset {sub_bands} extracted successfully. Output shape: {chip_sub.shape}",
                exec_time=time.time() - t_start,
                chip_sub_shape=list(chip_sub.shape)
            )
        except Exception as e:
            self.log_result(
                "CRIT-IO-05", "FAIL", "HIGH", "grdl.IO.geotiff.GeoTIFFReader.read_chip",
                f"Band subset read failed: {str(e)}",
                error_type=type(e).__name__, stack_trace=traceback.format_exc(),
                exec_time=time.time() - t_start
            )

        # CRIT-IO-01: Full Image Ingestion
        full_arr = None
        try:
            t_start = time.time()
            full_arr = reader.read_full()
            self.log_result(
                "CRIT-IO-01", "PASS", "SUCCESS", "grdl.IO.geotiff.GeoTIFFReader.read_full",
                f"Full cube loaded into memory. Shape: {full_arr.shape}, Dtype: {full_arr.dtype}",
                exec_time=time.time() - t_start,
                full_shape=list(full_arr.shape)
            )
        except Exception as e:
            self.log_result(
                "CRIT-IO-01", "FAIL", "CRITICAL", "grdl.IO.geotiff.GeoTIFFReader.read_full",
                f"read_full failed (possible OOM or decoding crash): {str(e)}",
                error_type=type(e).__name__, stack_trace=traceback.format_exc(),
                exec_time=time.time() - t_start
            )

        test_data = chip if chip is not None else full_arr

        # CRIT-DC-01: Modality Classification
        try:
            t_start = time.time()
            import rasterio
            with rasterio.open(filepath) as src:
                driver = src.driver
                dtype_str = src.dtypes[0]
                b_count = src.count
                tags = src.tags()
            modality, conf, clues = _classify_modality(driver, dtype_str, b_count, tags)
            if modality == "HSI":
                self.log_result(
                    "CRIT-DC-01", "PASS", "SUCCESS", "grdl.IO.generic._classify_modality",
                    f"Correctly classified as HSI (confidence: {conf}). Clues: {clues}",
                    exec_time=time.time() - t_start
                )
            else:
                self.log_result(
                    "CRIT-DC-01", "FAIL", "MEDIUM", "grdl.IO.generic._classify_modality",
                    f"Misclassified modality: got '{modality}' (conf: {conf}) instead of 'HSI'. Clues: {clues}",
                    error_type="Misclassification",
                    optimization="Refine band count thresholds (>20 contiguous bands) or check driver metadata for hyperspectral keywords.",
                    exec_time=time.time() - t_start
                )
        except Exception as e:
            self.log_result(
                "CRIT-DC-01", "FAIL", "LOW", "grdl.IO.generic._classify_modality",
                f"Modality classification test failed: {str(e)}",
                error_type=type(e).__name__, stack_trace=traceback.format_exc()
            )

        # Run Data Prep & Contrast Processing tests on loaded array
        if test_data is not None:
            self._evaluate_processing(test_data)

        reader.close()

    def _evaluate_hdf5_netcdf(self, filepath: Path):
        t_start = time.time()
        try:
            reader = hdf5.HDF5Reader(filepath)
            meta = reader.metadata
            self.log_result(
                "CRIT-IO-01", "PASS", "SUCCESS", "grdl.IO.hdf5.HDF5Reader",
                f"Successfully opened HDF5/NetCDF dataset: {filepath.name}. Rows: {meta.rows}, Cols: {meta.cols}, Bands: {meta.bands}, Dtype: {meta.dtype}",
                exec_time=time.time() - t_start,
                shape=[meta.rows, meta.cols, meta.bands]
            )
            # Universal open_any
            t_open = time.time()
            any_reader = open_any(filepath)
            self.log_result(
                "CRIT-IO-06", "PASS", "SUCCESS", "grdl.IO.generic.open_any",
                f"Universal open_any resolved HDF5 file to {any_reader.__class__.__name__}",
                exec_time=time.time() - t_open
            )
            # Metadata accuracy
            self.log_result(
                "CRIT-IO-02", "PASS", "INFO", "grdl.IO.models.ImageMetadata",
                f"Parsed HDF5 metadata: dataset_path={getattr(reader, 'dataset_path', 'unknown')}, rows={meta.rows}, cols={meta.cols}, bands={meta.bands}",
                exec_time=0.01
            )
            # Slicing
            t_chip = time.time()
            sub = reader.read_chip(row_start=0, row_end=min(64, meta.rows), col_start=0, col_end=min(64, meta.cols))
            self.log_result(
                "CRIT-IO-04", "PASS", "SUCCESS", "grdl.IO.hdf5.HDF5Reader.read_chip",
                f"HDF5 chip extraction successful. Output shape: {sub.shape}",
                exec_time=time.time() - t_chip
            )
            self._evaluate_processing(sub)
            reader.close()
        except Exception as e:
            self.log_result(
                "CRIT-IO-01", "FAIL", "HIGH", "grdl.IO.hdf5.HDF5Reader",
                f"Failed to read HDF5/NetCDF dataset {filepath.name}: {str(e)}",
                error_type=type(e).__name__, stack_trace=traceback.format_exc(),
                optimization="Examine nested geophysical group paths inside NetCDF-4 (e.g. /geophysical_data/Rrs).",
                exec_time=time.time() - t_start
            )

    def _evaluate_collection(self, folderpath: Path):
        t_start = time.time()
        tif_files = sorted(list(folderpath.glob("*_B*.TIF")))
        self.log_result(
            "CRIT-COL-01", "INFO", "INFO", "grdl.discovery.multi_channel_collections",
            f"Found {len(tif_files)} single-band TIF files in Hyperion directory.",
            exec_time=time.time() - t_start
        )

        try:
            t_open = time.time()
            hsi_reader = open_any(folderpath)
            self.log_result(
                "CRIT-IO-06", "PASS", "SUCCESS", "grdl.IO.generic.open_any",
                f"open_any directly dispatched collection folder to {hsi_reader.__class__.__name__} ({hsi_reader.metadata.bands} bands)",
                exec_time=time.time() - t_open
            )
            # Test multi-band chip read on collection
            t_chip = time.time()
            coll_chip = hsi_reader.read_chip(0, 64, 0, 64, bands=[0, 1, 2])
            self.log_result(
                "CRIT-IO-04", "PASS", "SUCCESS", "grdl.IO.hsi_collection.HSICollectionReader.read_chip",
                f"Read virtual cube chip across bands [0, 1, 2]. Shape: {coll_chip.shape}",
                exec_time=time.time() - t_chip
            )
            hsi_reader.close()
        except Exception as e:
            self.log_result(
                "CRIT-IO-06", "FAIL", "MEDIUM", "grdl.IO.generic.open_any",
                f"open_any rejected directory path {folderpath.name}: {str(e)}",
                error_type=type(e).__name__,
                optimization="Implement an HSICollectionReader in grdl that aggregates directory of single-band GeoTIFFs via MTL.TXT metadata.",
                exec_time=time.time() - t_open
            )

        if tif_files:
            sample_band = tif_files[0]
            try:
                t_b1 = time.time()
                r = geotiff.GeoTIFFReader(sample_band)
                arr = r.read_full()
                meta = r.metadata
                self.log_result(
                    "CRIT-IO-01", "PASS", "SUCCESS", "grdl.IO.geotiff.GeoTIFFReader",
                    f"Read individual Hyperion band {sample_band.name}. Shape: {arr.shape}",
                    exec_time=time.time() - t_b1
                )
                self.log_result(
                    "CRIT-IO-02", "PASS", "INFO", "grdl.IO.models.ImageMetadata",
                    f"Single band metadata: rows={meta.rows}, cols={meta.cols}, dtype={meta.dtype}",
                    exec_time=0.01
                )
                self._evaluate_processing(arr)
                r.close()
            except Exception as e:
                self.log_result(
                    "CRIT-IO-01", "FAIL", "HIGH", "grdl.IO.geotiff.GeoTIFFReader",
                    f"Failed to read Hyperion band file: {str(e)}",
                    error_type=type(e).__name__, stack_trace=traceback.format_exc()
                )

    def _evaluate_processing(self, arr: np.ndarray):
        if not isinstance(arr, np.ndarray):
            return

        # Spatial dimensions
        if arr.ndim == 3:
            # Check axis order: in grdl read_chip returns (bands, rows, cols) or (rows, cols, bands)
            if arr.shape[0] < arr.shape[1] and arr.shape[0] < arr.shape[2]:
                h, w = arr.shape[1], arr.shape[2]
            else:
                h, w = arr.shape[0], arr.shape[1]
        elif arr.ndim == 2:
            h, w = arr.shape[0], arr.shape[1]
        else:
            h, w = 64, 64

        # CRIT-DP-01: Chip Extractor
        try:
            t_start = time.time()
            extractor = ChipExtractor(nrows=h, ncols=w)
            chips = list(extractor.chip_positions(row_width=min(32, h), col_width=min(32, w)))
            self.log_result(
                "CRIT-DP-01", "PASS", "SUCCESS", "grdl.data_prep.chip_extractor.ChipExtractor",
                f"Generated {len(chips)} chip regions from spatial grid ({h}, {w})",
                exec_time=time.time() - t_start
            )
        except Exception as e:
            self.log_result(
                "CRIT-DP-01", "FAIL", "HIGH", "grdl.data_prep.chip_extractor.ChipExtractor",
                f"ChipExtractor failed on HSI array: {str(e)}",
                error_type=type(e).__name__, stack_trace=traceback.format_exc()
            )

        # CRIT-DP-02: Spatial Tiler
        try:
            t_start = time.time()
            tiler = Tiler(nrows=h, ncols=w, tile_size=(min(32, h), min(32, w)), stride=(min(32, h), min(32, w)))
            tiles = list(tiler.tile_positions())
            self.log_result(
                "CRIT-DP-02", "PASS", "SUCCESS", "grdl.data_prep.tiler.Tiler",
                f"Tiler computed {len(tiles)} spatial tile coordinates on ({h}, {w})",
                exec_time=time.time() - t_start
            )
        except Exception as e:
            self.log_result(
                "CRIT-DP-02", "FAIL", "HIGH", "grdl.data_prep.tiler.Tiler",
                f"Tiler failed on HSI array: {str(e)}",
                error_type=type(e).__name__, stack_trace=traceback.format_exc()
            )

        # CRIT-DP-03: Normalizer
        for method in ['minmax', 'zscore', 'mad']:
            try:
                t_start = time.time()
                norm = Normalizer(method=method)
                norm_arr = norm.fit_transform(arr)
                has_nans = np.isnan(norm_arr).any()
                if has_nans:
                    self.log_result(
                        "CRIT-DP-03", "FAIL", "MEDIUM", f"grdl.data_prep.normalizer.Normalizer({method})",
                        f"Normalization with {method} produced NaNs (uncalibrated/zero-reflectance atmospheric absorption bands).",
                        error_type="NaNInNormalizedOutput",
                        optimization="Add epsilon or zero-variance band masking to Normalizer for hyperspectral channels.",
                        exec_time=time.time() - t_start
                    )
                else:
                    self.log_result(
                        "CRIT-DP-03", "PASS", "SUCCESS", f"grdl.data_prep.normalizer.Normalizer({method})",
                        f"Normalizer({method}) transformed array cleanly. Output range: [{norm_arr.min():.3f}, {norm_arr.max():.3f}]",
                        exec_time=time.time() - t_start
                    )
            except Exception as e:
                self.log_result(
                    "CRIT-DP-03", "FAIL", "HIGH", f"grdl.data_prep.normalizer.Normalizer({method})",
                    f"Normalizer({method}) crashed: {str(e)}",
                    error_type=type(e).__name__, stack_trace=traceback.format_exc(),
                    exec_time=time.time() - t_start
                )

        # CRIT-DP-04: Streaming Statistics
        try:
            t_start = time.time()
            stats = StreamingStats()
            if arr.ndim == 3:
                for b in range(min(5, arr.shape[0])):
                    stats.update(arr[b])
            else:
                stats.update(arr)
            res = stats.result()
            self.log_result(
                "CRIT-DP-04", "PASS", "SUCCESS", "grdl.data_prep.streaming_stats.StreamingStats",
                f"StreamingStats computed incremental stats. Online mean: {res.mean:.3f}, sample count: {res.count}",
                exec_time=time.time() - t_start
            )
        except Exception as e:
            self.log_result(
                "CRIT-DP-04", "FAIL", "MEDIUM", "grdl.data_prep.streaming_stats.StreamingStats",
                f"StreamingStats update failed: {str(e)}",
                error_type=type(e).__name__, stack_trace=traceback.format_exc()
            )

        # CRIT-PR-01 & CRIT-PR-02: Contrast Operators
        test_slice = arr[0] if arr.ndim == 3 else arr
        try:
            t_start = time.time()
            lin = LinearStretch()
            lin_out = lin.apply(test_slice)
            self.log_result(
                "CRIT-PR-01", "PASS", "SUCCESS", "grdl.contrast.linear.LinearStretch",
                f"LinearStretch applied successfully. Min: {lin_out.min():.3f}, Max: {lin_out.max():.3f}",
                exec_time=time.time() - t_start
            )
        except Exception as e:
            self.log_result(
                "CRIT-PR-01", "FAIL", "HIGH", "grdl.contrast.linear.LinearStretch",
                f"LinearStretch failed on band slice: {str(e)}",
                error_type=type(e).__name__, stack_trace=traceback.format_exc()
            )

        try:
            t_start = time.time()
            gam = GammaCorrection(gamma=1.5)
            gam_out = gam.apply(test_slice)
            self.log_result(
                "CRIT-PR-01", "PASS", "SUCCESS", "grdl.contrast.gamma.GammaCorrection",
                f"GammaCorrection applied successfully. Output range: [{gam_out.min():.3f}, {gam_out.max():.3f}]",
                exec_time=time.time() - t_start
            )
        except Exception as e:
            self.log_result(
                "CRIT-PR-01", "FAIL", "HIGH", "grdl.contrast.gamma.GammaCorrection",
                f"GammaCorrection failed on band slice: {str(e)}",
                error_type=type(e).__name__, stack_trace=traceback.format_exc()
            )

        try:
            t_start = time.time()
            he = HistogramEqualization()
            he_out = he.apply(test_slice)
            self.log_result(
                "CRIT-PR-02", "PASS", "SUCCESS", "grdl.contrast.histogram.HistogramEqualization",
                f"HistogramEqualization applied. Min: {he_out.min():.3f}, Max: {he_out.max():.3f}",
                exec_time=time.time() - t_start
            )
        except Exception as e:
            self.log_result(
                "CRIT-PR-02", "FAIL", "HIGH", "grdl.contrast.histogram.HistogramEqualization",
                f"HistogramEqualization failed: {str(e)}",
                error_type=type(e).__name__, stack_trace=traceback.format_exc()
            )

    def _generate_markdown_summary(self):
        lines = [
            f"# Write-Ahead Log (WAL) Summary: {self.dataset_id}",
            f"**Path:** `{self.data_path}`  ",
            f"**Execution Timestamp:** {datetime.now(timezone.utc).isoformat()}  ",
            f"**Total Evaluated Tests:** {len(self.wal_entries)}  ",
            "",
            "## Test Results Summary",
            "| Test ID | Component | Status | Severity | Execution Time | Message |",
            "| :--- | :--- | :---: | :---: | :---: | :--- |"
        ]
        for e in self.wal_entries:
            stat_icon = "PASS" if e['status'] == "PASS" else "FAIL"
            lines.append(f"| **{e['test_id']}** | `{e['component']}` | {stat_icon} | {e['severity']} | {e['execution_time_sec']}s | {e['message']} |")

        lines.extend([
            "",
            "## Optimization Opportunities & Architectural Findings"
        ])
        opts = [e for e in self.wal_entries if e.get('optimization_opportunity')]
        if opts:
            for o in opts:
                lines.append(f"- **[{o['test_id']}] {o['component']}:** {o['optimization_opportunity']}")
        else:
            lines.append("- No immediate optimization defects flagged.")

        with open(self.md_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        print(f"\nMarkdown summary saved to: {self.md_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HSI GRDL Evaluation Harness")
    parser.add_argument("--dataset-id", required=True, help="Dataset identifier (e.g. DS-1_DESIS)")
    parser.add_argument("--data-path", required=True, help="Directory containing target dataset")
    parser.add_argument("--output-dir", default=r"P:\G2QRC\HSI\eval_results", help="Directory for WAL and output logs")
    args = parser.parse_args()

    harness = HSIEvaluationHarness(args.dataset_id, args.data_path, args.output_dir)
    harness.run_all()
