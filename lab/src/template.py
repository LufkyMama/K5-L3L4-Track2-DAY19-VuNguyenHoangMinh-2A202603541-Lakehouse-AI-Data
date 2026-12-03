"""LAB 19 Starter Template — Day 19: Lakehouse & AI Data Management (LogiX-VN Zero-Key Edition).

Runs five core milestones and the v2-to-v3 stretch:
- Milestone 1 (Core — Primary Grading Proof): build_run_manifest, run_time_travel_proof
- Milestone 2 (Core): run_direct_vs_catalog_drill
- Milestone 3 (Core — Primary Grading Proof): run_delete_but_still_there_drill
- Milestone 4 (Core — Primary Grading Proof): reembed_incremental, run_hash_keyed_reembed_drill
- Milestone 5 (Core): run_partition_pruning_drill
- Stretch S1 (Integrated Drill): run_v2_to_v3_upgrade_drill

Run smoke test anytime:
    python lab/src/template.py
"""

from __future__ import annotations

import json
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from lakehouse_engine import (
    DeterministicMrlEmbedder,
    DirectPathTableReader,
    LocalIcebergCatalog,
    compute_chunk_hash,
)

RAW_DATA_DIR = Path(__file__).resolve().parent.parent / "raw-data"
POLICY_TABLE = "logix.policy_chunks"
V1_CORPUS = "logix_corpus_v1.json"
V2_CORPUS = "logix_corpus_v2_update.json"


def load_chunks(filename: str) -> List[Dict[str, Any]]:
    chunks = json.loads((RAW_DATA_DIR / filename).read_text(encoding="utf-8"))
    for chunk in chunks:
        chunk["chunk_hash"] = compute_chunk_hash(chunk["text"])
    return chunks


# =============================================================================
# MILESTONE 1 (Core · 25m — Primary Grading Proof): Time-Travel Proof & Run Manifest
# =============================================================================
def build_run_manifest(
    run_id: str,
    table_name: str,
    snapshot_id: int,
    model_id: str = "Qwen3-Embedding-0.6B-LocalZeroKey",
    dimension: int = 64,
    prompt_version: str = "ops-assistant-v2.3",
    index_version: str = "cosine-mrl64-v1",
) -> Dict[str, Any]:
    """Construct the reproducibility contract JSON object pinning
    snapshot_id alongside model_id, dimension, prompt_version, and index_version.
    """
    return {
        "run_id": run_id,
        "table": table_name,
        "snapshot_id": int(snapshot_id),
        "model_id": model_id,
        "dimension": int(dimension),
        "prompt_version": prompt_version,
        "index_version": index_version,
    }


def run_time_travel_proof(warehouse_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Read the pinned corpus after the latest policy has changed."""
    base_dir = Path(warehouse_dir) if warehouse_dir is not None else Path(tempfile.mkdtemp(prefix="lab19-m1-"))
    catalog = LocalIcebergCatalog(base_dir)
    table = catalog.create_table(POLICY_TABLE)
    snap_v1, _ = table.append_rows(load_chunks(V1_CORPUS))

    manifest_path = base_dir / "run_manifest.json"
    manifest = build_run_manifest("run-20261202-1610-001", POLICY_TABLE, snap_v1)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    snap_v2 = table.replace_rows_by_key(load_chunks(V2_CORPUS))

    pinned_run = json.loads(manifest_path.read_text(encoding="utf-8"))
    pinned_table = catalog.load_table(pinned_run["table"])
    historical_rows = pinned_table.read_rows(snapshot_id=pinned_run["snapshot_id"])
    latest_rows = table.read_rows()
    current_snapshot = table.current_snapshot_id

    return {
        "manifest_path": str(manifest_path),
        "snap_v1": snap_v1,
        "snap_v2": snap_v2,
        "current_snapshot_after_time_travel": current_snapshot,
        "historical_cod_text": next(row["text"] for row in historical_rows if row["chunk_id"] == "CHUNK-COD-01A"),
        "latest_cod_text": next(row["text"] for row in latest_rows if row["chunk_id"] == "CHUNK-COD-01A"),
        "historical_chunk_hashes": [row["chunk_hash"] for row in historical_rows],
        "read_did_not_rollback": current_snapshot == snap_v2,
    }


# =============================================================================
# MILESTONE 2 (Core · 15m): Direct Path (Read-Only) vs. Catalog Read/Write
# =============================================================================
def run_direct_vs_catalog_drill(warehouse_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Compare direct metadata access with writes through the catalog."""
    if warehouse_dir is None:
        with tempfile.TemporaryDirectory(prefix="lab19-m2-") as tmp:
            return run_direct_vs_catalog_drill(Path(tmp))

    catalog = LocalIcebergCatalog(Path(warehouse_dir))
    table = catalog.create_table(POLICY_TABLE)
    snap_before, _ = table.append_rows(load_chunks(V1_CORPUS))
    direct_reader = DirectPathTableReader(table.metadata_path)
    direct_count = len(direct_reader.read_rows())
    extra_rows = load_chunks("logix_recalled_chunk.json")
    try:
        direct_reader.write_rows(extra_rows)
    except PermissionError:
        direct_write_blocked = True
    else:
        direct_write_blocked = False

    catalog_table = catalog.load_table(POLICY_TABLE)
    snap_after, _ = catalog_table.append_rows(extra_rows)
    return {
        "direct_read_count": direct_count,
        "direct_write_blocked": direct_write_blocked,
        "catalog_count_after_write": len(catalog_table.read_rows()),
        "catalog_snapshot_advanced": snap_after > snap_before,
    }


# =============================================================================
# MILESTONE 3 (Core · 20m — Primary Grading Proof): Delete-But-Still-There
# =============================================================================
def run_delete_but_still_there_drill(warehouse_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Check row visibility and file retention at each step of a recall."""
    if warehouse_dir is None:
        with tempfile.TemporaryDirectory(prefix="lab19-m3-") as tmp:
            return run_delete_but_still_there_drill(Path(tmp))

    catalog = LocalIcebergCatalog(Path(warehouse_dir))
    table = catalog.create_table(POLICY_TABLE)
    table.append_rows(load_chunks(V1_CORPUS))
    recalled_rows = load_chunks("logix_recalled_chunk.json")
    recalled_id = recalled_rows[0]["chunk_id"]
    snap_before_delete, recall_file = table.append_rows(recalled_rows)

    table.logical_delete([recalled_id])
    present_in_latest = any(row["chunk_id"] == recalled_id for row in table.read_rows())
    prior_rows = table.read_rows(snapshot_id=snap_before_delete)
    present_in_prior = any(row["chunk_id"] == recalled_id for row in prior_rows)
    exists_after_delete = recall_file.exists()

    table.expire_snapshots(keep_last=1)
    try:
        table.read_rows(snapshot_id=snap_before_delete)
    except KeyError:
        prior_readable = False
    else:
        prior_readable = True
    exists_after_expire = recall_file.exists()

    removed_files = table.remove_orphan_files()
    return {
        "present_in_latest": present_in_latest,
        "present_in_prior_snapshot": present_in_prior,
        "physical_file_exists_after_delete": exists_after_delete,
        "prior_snapshot_readable_after_expire": prior_readable,
        "physical_file_exists_after_expire_before_orphan": exists_after_expire,
        "physical_file_exists_after_orphan_cleanup": recall_file.exists(),
        "removed_orphan_files": removed_files,
    }


# =============================================================================
# MILESTONE 4 (Core · 25m — Primary Grading Proof): Hash-Keyed Incremental Re-Embed
# =============================================================================
def reembed_incremental(
    chunks: List[Dict[str, Any]],
    existing_embeddings: List[Dict[str, Any]],
    embedder: DeterministicMrlEmbedder,
    model_id: str,
    dimension: int,
) -> List[Dict[str, Any]]:
    """Incrementally embed ONLY chunks whose composite key
    `(chunk_hash, model_id, dimension)` does not yet exist in `existing_embeddings`.

    CRITICAL: Preserve ALL prior rows in `existing_embeddings` so old and new vectors
    coexist on separate rows during model/dimension cutover!
    """
    output = list(existing_embeddings)
    seen_keys = {
        (str(row["chunk_hash"]), str(row["model_id"]), int(row["dimension"]))
        for row in output
    }
    model_id = str(model_id)
    dimension = int(dimension)
    for chunk in chunks:
        chunk_hash = str(chunk.get("chunk_hash") or compute_chunk_hash(chunk["text"]))
        key = (chunk_hash, model_id, dimension)
        if key in seen_keys:
            continue
        output.append({
            "chunk_id": chunk["chunk_id"],
            "chunk_hash": chunk_hash,
            "model_id": model_id,
            "dimension": dimension,
            "embedding": embedder.embed(chunk["text"], dimension=dimension),
        })
        seen_keys.add(key)
    return output


def run_hash_keyed_reembed_drill() -> Dict[str, Any]:
    """Run incremental re-embedding on v1 (8 chunks) -> v2 (2 changed chunks) -> MRL dim cutover (64 -> 128).

    Expected return keys:
        - initial_embed_calls: int          (should be 8)
        - incremental_embed_calls: int      (should be 2 — ONLY changed chunks!)
        - cutover_dim128_calls: int         (should be 8)
        - total_embedding_rows: int         (8 initial + 2 changed at dim64 + 8 at dim128 = 18)
        - has_both_dim64_and_dim128: bool   (True — vector coexistence!)
    """
    embedder = DeterministicMrlEmbedder()
    v1_chunks = load_chunks(V1_CORPUS)
    v2_chunks = load_chunks(V2_CORPUS)

    embedder.reset_counter()
    embs_v1 = reembed_incremental(v1_chunks, [], embedder, embedder.model_id, dimension=64)
    initial_calls = embedder.call_count

    embedder.reset_counter()
    embs_v2 = reembed_incremental(v2_chunks, embs_v1, embedder, embedder.model_id, dimension=64)
    incremental_calls = embedder.call_count

    embedder.reset_counter()
    embs_cutover = reembed_incremental(v2_chunks, embs_v2, embedder, embedder.model_id, dimension=128)
    cutover_calls = embedder.call_count

    dims_present = {int(r["dimension"]) for r in embs_cutover}
    return {
        "initial_embed_calls": initial_calls,
        "incremental_embed_calls": incremental_calls,
        "cutover_dim128_calls": cutover_calls,
        "total_embedding_rows": len(embs_cutover),
        "has_both_dim64_and_dim128": (64 in dims_present and 128 in dims_present),
    }


# =============================================================================
# MILESTONE 5 (Core · 10m): Partition Pruning (bucket + truncate)
# =============================================================================
def run_partition_pruning_drill(warehouse_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Write depot groups separately and inspect pruning for HN-CG."""
    if warehouse_dir is None:
        with tempfile.TemporaryDirectory(prefix="lab19-m5-") as tmp:
            return run_partition_pruning_drill(Path(tmp))

    catalog = LocalIcebergCatalog(Path(warehouse_dir))
    table = catalog.create_table(
        "logix.policy_chunks_partitioned",
        partition_spec={"depot_buckets": 4, "region_truncate": 2},
    )
    chunks_by_depot = defaultdict(list)
    for chunk in load_chunks(V1_CORPUS):
        chunks_by_depot[chunk["depot_id"]].append(chunk)
    for depot_chunks in chunks_by_depot.values():
        table.append_rows(depot_chunks)

    plan = table.explain_pruning(region_prefix="HN", depot_id="HN-CG")
    return {
        "total_files": plan["total_files"],
        "files_scanned": plan["files_scanned"],
        "files_pruned": plan["files_pruned"],
        "matched_chunk_ids": sorted(row["chunk_id"] for row in plan["matched_rows"]),
    }


# =============================================================================
# STRETCH S1 (Bonus / Integrated): Iceberg v2 -> v3 Upgrade Drill (Puffin DV + _row_id)
# =============================================================================
def run_v2_to_v3_upgrade_drill(warehouse_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Read snapshots from before and after a simulated v3 deletion."""
    if warehouse_dir is None:
        with tempfile.TemporaryDirectory(prefix="lab19-s1-") as tmp:
            return run_v2_to_v3_upgrade_drill(Path(tmp))

    catalog = LocalIcebergCatalog(Path(warehouse_dir))
    table = catalog.create_table("logix.policy_v2_to_v3", format_version=2)
    snap_v2, _ = table.append_rows(load_chunks(V1_CORPUS))
    table.upgrade_to_v3()
    snap_v3 = table.logical_delete(["CHUNK-SLA-04B"])
    v2_rows = table.read_rows(snapshot_id=snap_v2)
    v3_rows = table.read_rows(snapshot_id=snap_v3)
    return {
        "format_version_after_upgrade": table.format_version,
        "v2_snapshot_count": len(v2_rows),
        "v3_snapshot_count": len(v3_rows),
        "puffin_dv_created": any((table.table_dir / "puffin").glob("dv-*.json")),
        "row_ids_present": bool(v3_rows) and all(row.get("_row_id") is not None for row in v3_rows),
    }


def main() -> None:
    """Run the demonstrations in isolated temporary warehouses."""
    print("=== LAB 19 Smoke Run ===")
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        m1 = run_time_travel_proof(base / "m1")
        print(f"[M1 Time Travel]        read_did_not_rollback={m1['read_did_not_rollback']}")
        m2 = run_direct_vs_catalog_drill(base / "m2")
        print(f"[M2 Direct vs Catalog]  direct_write_blocked={m2['direct_write_blocked']}")
        m3 = run_delete_but_still_there_drill(base / "m3")
        print(
            f"[M3 Delete-Still-There] exists_after_delete={m3['physical_file_exists_after_delete']} "
            f"| exists_after_purge={m3['physical_file_exists_after_orphan_cleanup']}"
        )
        m4 = run_hash_keyed_reembed_drill()
        print(
            f"[M4 Hash Re-Embed]      initial={m4['initial_embed_calls']} "
            f"| incremental={m4['incremental_embed_calls']}"
        )
        m5 = run_partition_pruning_drill(base / "m5")
        print(f"[M5 Partition Pruning]  files_pruned={m5['files_pruned']}")
        s1 = run_v2_to_v3_upgrade_drill(base / "s1")
        print(f"[S1 Iceberg v2 -> v3]   format_version={s1['format_version_after_upgrade']}")
    print("Smoke run completed.")


if __name__ == "__main__":
    main()
