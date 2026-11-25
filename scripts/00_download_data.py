#!/usr/bin/env python3
"""Download and verify public spatial omics and spatial CRISPR datasets.

Usage:
  python scripts/00_download_data.py --data-dir ./data
  python scripts/00_download_data.py --data-dir ./data --verify-only
  python scripts/00_download_data.py --data-dir ./data --cohort gse193460 gse319277
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import tarfile
import urllib.request
from pathlib import Path

from data_io import resolve_dirs

DATASETS = {
    "xenium_rcc": {
        "cohort_name": "Xenium Human Renal Cell Carcinoma (RCC) discovery cohort",
        "accession": "10x Genomics Xenium Human Kidney FFPE RNA+Protein (465,534 XOA cells)",
        "portal_url": "https://www.10xgenomics.com/datasets",
        "expected_files": ["xenium_rcc_genes.h5ad", "xenium_rcc_proteins.h5ad"],
        "notes": "Convert 10x Genomics Xenium FFPE RCC RNA and protein outputs to AnnData (.h5ad).",
    },
    "xenium_ccrcc_690k": {
        "cohort_name": "Xenium Human Clear-Cell RCC (ccRCC) external replication specimen",
        "accession": "10x Genomics Xenium V1 Human Clear Cell Renal Cell Carcinoma FFPE Protein (690,322 cells)",
        "portal_url": "https://www.10xgenomics.com/datasets/xenium-protein-ffpe-human-renal-ccrcc",
        "expected_files": [
            "xenium_ccrcc_690k/ccrcc_690k_cell_feature_matrix.h5",
            "xenium_ccrcc_690k/ccrcc_690k_cells.parquet",
            "xenium_ccrcc_690k/ccrcc_690k_cell_groups.csv",
            "xenium_ccrcc_690k/ccrcc_690k_analysis.tar.gz",
        ],
        "notes": "477-gene (hMulti_v1 + hKidney_100g) + 27-plex protein FFPE ccRCC co-assay.",
    },
    "cosmx_breast": {
        "cohort_name": "CosMx Human Breast Carcinoma atlas",
        "accession": "Bruker Spatial Biology CosMx FFPE Human Breast Multiomic",
        "portal_url": "https://nanostring.com/products/cosmx-spatial-molecular-imager/ffpe-dataset/",
        "expected_files": ["cosmx_breast_compact.h5ad"],
        "notes": "Bruker/NanoString CosMx WTA + 68-plex protein FFPE breast dataset.",
    },
    "crc_codex": {
        "cohort_name": "Schurch 35-Patient Human CRC CODEX cohort",
        "accession": "Mendeley Data doi:10.17632/mpjzbtfgfr.1",
        "portal_url": "https://data.mendeley.com/datasets/mpjzbtfgfr/1",
        "expected_files": ["crc_codex_schurch/CRC_clusters_neighborhoods_markers.csv"],
        "notes": "56-marker CODEX single-cell table across 140 cores and 35 patients.",
    },
    "perturbmulti": {
        "cohort_name": "Saunders PerturbMulti Mouse Liver screen",
        "accession": "HuggingFace: xingjiepan/PerturbMulti",
        "hf_repo": "xingjiepan/PerturbMulti",
        "hf_files": {
            "RNA_scaled_crispr_screen_20240615.h5ad": "perturbmulti_rna_crispr.h5ad",
            "protein_intensities_crispr_screen_20240615.h5ad": "perturbmulti_protein_crispr.h5ad",
        },
        "expected_files": ["perturbmulti_rna_crispr.h5ad", "perturbmulti_protein_crispr.h5ad"],
        "notes": "209-gene MERFISH + 18-plex protein CRISPR screen.",
    },
    "perturbmap_micsss": {
        "cohort_name": "Dhainaut Perturb-map KP Lung screen (MICSSS)",
        "accession": "EMBL-EBI BioStudies S-BIAD267 + Cell 2022 mmc4.xlsx",
        "biostudies_url": "https://www.ebi.ac.uk/biostudies/api/v1/studies/S-BIAD267",
        "expected_files": ["sbiad267_perturbmap/mmc4.xlsx", "sbiad267_perturbmap/json"],
        "notes": "82 GeoJSON clonal boundary files + mmc4.xlsx immune quantification tables.",
    },
    "gse193460": {
        "cohort_name": "Dhainaut Perturb-map KP Lung Visium sections",
        "accession": "NCBI GEO GSE193460",
        "urls": [
            (
                "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE193nnn/GSE193460/suppl/GSE193460_RAW.tar",
                "perturbmap_GSE193460/GSE193460_RAW.tar",
            ),
        ],
        "expected_files": ["perturbmap_GSE193460/extracted"],
        "notes": "4 Visium KP lung tumor sections (KP_1..KP_4).",
    },
    "gse274447": {
        "cohort_name": "Shen Brain Spatial Perturb-seq cohort",
        "accession": "NCBI GEO GSE274447",
        "urls": [
            (
                "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE274nnn/GSE274447/suppl/GSE274447_RAW.tar",
                "perturb_brain_gse274447/GSE274447_RAW.tar",
            ),
        ],
        "expected_files": ["perturb_brain_gse274447/spatial"],
        "notes": "3 Stereo-seq mouse brain CRISPR cellbin GEF chips.",
    },
    "gse319277": {
        "cohort_name": "Baysoy Perturb-DBiT cohort",
        "accession": "NCBI GEO GSE319277",
        "urls": [
            (
                "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE319nnn/GSE319277/suppl/GSE319277_RAW.tar",
                "perturb_dbit_GSE319277_RAW.tar",
            ),
        ],
        "expected_files": ["perturb_dbit_GSE319277_RAW.tar"],
        "notes": "14 sgRNA count tables across 11 GSM accessions.",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_url(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [exists] {dest.name} ({dest.stat().st_size:,} bytes)")
        return
    print(f"  [fetch]  {url} -> {dest}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)


def download_huggingface(repo_id: str, file_map: dict[str, str], data_dir: Path) -> None:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError("Install huggingface_hub to download PerturbMulti from HuggingFace.") from exc
    for remote_name, local_name in file_map.items():
        dest = data_dir / local_name
        if dest.exists() and dest.stat().st_size > 0:
            print(f"  [exists] {dest.name} ({dest.stat().st_size:,} bytes)")
            continue
        cached = Path(hf_hub_download(repo_id=repo_id, filename=remote_name, repo_type="dataset"))
        dest.parent.mkdir(parents=True, exist_ok=True)
        os.link(cached, dest) if cached.stat().st_dev == dest.parent.stat().st_dev else dest.write_bytes(cached.read_bytes())


def extract_geo_tar(tar_path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if any(out_dir.iterdir()):
        return
    print(f"  [unpack] {tar_path.name} -> {out_dir}")
    with tarfile.open(tar_path, "r:*") as tf:
        tf.extractall(out_dir)


def verify_cohort(key: str, data_dir: Path) -> tuple[bool, list[str]]:
    spec = DATASETS[key]
    missing = []
    for rel in spec["expected_files"]:
        p = data_dir / rel
        if not p.exists() or (p.is_file() and p.stat().st_size == 0) or (p.is_dir() and not any(p.iterdir())):
            missing.append(rel)
    return len(missing) == 0, missing


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and verify public cohorts.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Target data directory (default: $DATA_DIR or ./data)")
    parser.add_argument("--cohort", nargs="*", choices=sorted(DATASETS), default=sorted(DATASETS))
    parser.add_argument("--verify-only", action="store_true", help="Only check expected files without downloading")
    args = parser.parse_args()

    data_dir, _, _ = resolve_dirs(data_dir=args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    all_ok = True
    for key in args.cohort:
        spec = DATASETS[key]
        print(f"\n[{key}] {spec['cohort_name']} ({spec['accession']})")
        if not args.verify_only:
            if "urls" in spec:
                for url, rel in spec["urls"]:
                    target = data_dir / rel
                    download_url(url, target)
                    if key == "gse193460" and target.name.endswith(".tar"):
                        extract_geo_tar(target, data_dir / "perturbmap_GSE193460/extracted")
                    elif key == "gse274447" and target.name.endswith(".tar"):
                        extract_geo_tar(target, data_dir / "perturb_brain_gse274447/spatial")
            elif "hf_repo" in spec:
                download_huggingface(spec["hf_repo"], spec["hf_files"], data_dir)
            else:
                print(f"  [manual/portal] Retrieve from {spec['portal_url'] if 'portal_url' in spec else spec['biostudies_url']}")
                print(f"                  Note: {spec['notes']}")

        ok, missing = verify_cohort(key, data_dir)
        if ok:
            print("  [OK] Verified present.")
        else:
            all_ok = False
            print(f"  [MISSING] {missing}")

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
