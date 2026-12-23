#!/usr/bin/env bash
set -euo pipefail
AUDIT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
if [[ "${1:-}" == "--run-portable" ]]; then
  python "$AUDIT_ROOT/run_portable_mmseqs.py" --output-dir "${2:?Supply a new output directory}"
  exit 0
fi
cat <<'RECORDED_COMMANDS'
# Display only. These four external-filter commands were recorded in the historical summaries.
# S4075 / training_to_benchmark
/tmp/ddg_check_mmseqs/bin/mmseqs easy-search /fs-computility-new/UPDZ11_zhanglujia/zhangchuanxi.p/ddg_check/data_revision/work/s4126/training_unique.fasta /fs-computility-new/UPDZ11_zhanglujia/zhangchuanxi.p/ddg_check/data_revision/work/s4126/benchmark_unique.fasta /fs-computility-new/UPDZ11_zhanglujia/zhangchuanxi.p/ddg_check/data_revision/results/homology_filter/s4126/training_to_benchmark.tsv /fs-computility-new/UPDZ11_zhanglujia/zhangchuanxi.p/ddg_check/data_revision/work/s4126/tmp_forward --min-seq-id 0.30 -c 0.40 --cov-mode 2 --alignment-mode 3 -s 7.5 -e 1e-3 --max-seqs 10000 --threads 16 --format-output query,target,fident,qcov,tcov,alnlen,evalue,bits
# S4075 / benchmark_to_training
/tmp/ddg_check_mmseqs/bin/mmseqs easy-search /fs-computility-new/UPDZ11_zhanglujia/zhangchuanxi.p/ddg_check/data_revision/work/s4126/benchmark_unique.fasta /fs-computility-new/UPDZ11_zhanglujia/zhangchuanxi.p/ddg_check/data_revision/work/s4126/training_unique.fasta /fs-computility-new/UPDZ11_zhanglujia/zhangchuanxi.p/ddg_check/data_revision/results/homology_filter/s4126/benchmark_to_training.tsv /fs-computility-new/UPDZ11_zhanglujia/zhangchuanxi.p/ddg_check/data_revision/work/s4126/tmp_reverse --min-seq-id 0.30 -c 0.40 --cov-mode 2 --alignment-mode 3 -s 7.5 -e 1e-3 --max-seqs 10000 --threads 16 --format-output query,target,fident,qcov,tcov,alnlen,evalue,bits
# MegaScale_clean / training_to_benchmark
/tmp/ddg_check_mmseqs/bin/mmseqs easy-search /fs-computility-new/UPDZ11_zhanglujia/zhangchuanxi.p/ddg_check/data_revision/work/megascale/training_unique.fasta /fs-computility-new/UPDZ11_zhanglujia/zhangchuanxi.p/ddg_check/data_revision/work/megascale/benchmark_unique.fasta /fs-computility-new/UPDZ11_zhanglujia/zhangchuanxi.p/ddg_check/data_revision/results/homology_filter/megascale/training_to_benchmark.tsv /fs-computility-new/UPDZ11_zhanglujia/zhangchuanxi.p/ddg_check/data_revision/work/megascale/tmp_forward --min-seq-id 0.30 -c 0.40 --cov-mode 2 --alignment-mode 3 -s 7.5 -e 1e-3 --max-seqs 10000 --threads 16 --format-output query,target,fident,qcov,tcov,alnlen,evalue,bits
# MegaScale_clean / benchmark_to_training
/tmp/ddg_check_mmseqs/bin/mmseqs easy-search /fs-computility-new/UPDZ11_zhanglujia/zhangchuanxi.p/ddg_check/data_revision/work/megascale/benchmark_unique.fasta /fs-computility-new/UPDZ11_zhanglujia/zhangchuanxi.p/ddg_check/data_revision/work/megascale/training_unique.fasta /fs-computility-new/UPDZ11_zhanglujia/zhangchuanxi.p/ddg_check/data_revision/results/homology_filter/megascale/benchmark_to_training.tsv /fs-computility-new/UPDZ11_zhanglujia/zhangchuanxi.p/ddg_check/data_revision/work/megascale/tmp_reverse --min-seq-id 0.30 -c 0.40 --cov-mode 2 --alignment-mode 3 -s 7.5 -e 1e-3 --max-seqs 10000 --threads 16 --format-output query,target,fident,qcov,tcov,alnlen,evalue,bits
# Parent-clustering calls are reconstructed from the preserved script, not recorded command logs.
# S4075 / reconstructed
mmseqs easy-search inputs/S4075/parent_sequences.fasta inputs/S4075/parent_sequences.fasta s4126/parent_cluster_hits.tsv s4126/tmp_parent_clusters --min-seq-id 0.30 -c 0.40 --cov-mode 2 --max-seqs 10000 --threads 8 --format-output query,target,fident,qcov,tcov
# MegaScale_clean / reconstructed
mmseqs easy-search inputs/MegaScale_clean/parent_sequences.fasta inputs/MegaScale_clean/parent_sequences.fasta megascale/parent_cluster_hits.tsv megascale/tmp_parent_clusters --min-seq-id 0.30 -c 0.40 --cov-mode 2 --max-seqs 10000 --threads 8 --format-output query,target,fident,qcov,tcov
RECORDED_COMMANDS
