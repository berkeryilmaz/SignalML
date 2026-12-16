import os
from pathlib import Path
from typing import List, Dict, Any, Optional, Set
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse
from app.core.config import EXPORTS_DIR, MODELS_DIR, DATASETS_DIR, resolve_storage_path
from app.core.database import get_db_connection
from app.core.security import resolve_safe_path, validate_safe_id, SecurityError

router = APIRouter(prefix="/api/exports", tags=["Exports & Downloads"])


@router.get("/list/{project_id}")
def list_exports(project_id: str):
    """Lists project-scoped export artifacts from DB, project export folder, and unowned flat exports."""
    try:
        project_id = validate_safe_id(project_id, "project_id")
    except SecurityError as e:
        raise HTTPException(status_code=400, detail=str(e))

    with get_db_connection() as conn:
        proj_rows = conn.execute(
            "SELECT id, project_id, export_type, name, file_path, size_bytes, created_at FROM exports WHERE project_id = ? ORDER BY created_at DESC",
            (project_id,),
        ).fetchall()
        other_rows = conn.execute(
            "SELECT name, file_path FROM exports WHERE project_id != ?",
            (project_id,),
        ).fetchall()

    exports_root = EXPORTS_DIR.resolve()
    proj_exports_dir = exports_root / project_id

    other_owned_resolved: Set[Path] = set()
    other_owned_flat_names: Set[str] = set()
    for r in other_rows:
        raw_fp = r["file_path"] or ""
        rp = resolve_storage_path(raw_fp)
        if rp is not None:
            try:
                rp_res = rp.resolve()
                other_owned_resolved.add(rp_res)
                if rp_res.parent == exports_root:
                    other_owned_flat_names.add(rp_res.name)
            except OSError:
                pass
        norm_fp = str(raw_fp).replace("\\", "/")
        if "/exports/" in norm_fp:
            sub = norm_fp.split("/exports/", 1)[1]
            if "/" not in sub and sub:
                other_owned_flat_names.add(sub)

    files: List[Dict[str, Any]] = []
    seen_paths: Set[Path] = set()

    def _build_entry(path_obj: Path, stat_size: Optional[int] = None, export_id: Optional[str] = None) -> Dict[str, Any]:
        resolved = path_obj.resolve()
        size = stat_size if stat_size is not None else resolved.stat().st_size
        if resolved.parent == proj_exports_dir:
            dl_url = f"/api/exports/download/{resolved.name}?project_id={project_id}"
        else:
            dl_url = f"/api/exports/download/{resolved.name}"
        entry: Dict[str, Any] = {
            "name": resolved.name,
            "size_bytes": size,
            "extension": resolved.suffix.lower(),
            "download_url": dl_url,
        }
        if export_id:
            entry["id"] = export_id
        return entry

    # 1. Exports registered in DB for this project
    for r in proj_rows:
        candidate = resolve_storage_path(r["file_path"])
        if candidate is None or not candidate.exists():
            fname = Path(r["file_path"] or r["name"]).name
            for cand_dir in (proj_exports_dir, exports_root):
                cand = cand_dir / fname
                if cand.exists():
                    candidate = cand
                    break
        if candidate is not None and candidate.exists() and candidate.is_file():
            resolved = candidate.resolve()
            if resolved not in seen_paths:
                seen_paths.add(resolved)
                files.append(_build_entry(resolved, stat_size=resolved.stat().st_size, export_id=r["id"]))

    # 2. Project-scoped subfolder EXPORTS_DIR / project_id
    if proj_exports_dir.exists() and proj_exports_dir.is_dir():
        for entry in os.scandir(proj_exports_dir):
            if entry.is_file():
                resolved = Path(entry.path).resolve()
                if resolved not in seen_paths:
                    seen_paths.add(resolved)
                    files.append(_build_entry(resolved, stat_size=entry.stat().st_size))

    # 3. Legacy flat EXPORTS_DIR files not owned by a different project in DB
    if EXPORTS_DIR.exists():
        for entry in os.scandir(EXPORTS_DIR):
            if entry.is_file():
                resolved = Path(entry.path).resolve()
                if resolved in seen_paths:
                    continue
                if resolved in other_owned_resolved or entry.name in other_owned_flat_names:
                    continue
                seen_paths.add(resolved)
                files.append(_build_entry(resolved, stat_size=entry.stat().st_size))

    return files


@router.get("/download/{filename}")
def download_export_file(
    filename: str,
    project_id: Optional[str] = Query(default=None),
):
    """Safely downloads an exported file."""
    try:
        validate_safe_id(filename, "filename")
        if project_id is not None:
            project_id = validate_safe_id(project_id, "project_id")
            proj_target = resolve_safe_path(EXPORTS_DIR / project_id, filename)
            if proj_target.exists() and proj_target.is_file():
                target = proj_target
            else:
                target = resolve_safe_path(EXPORTS_DIR, filename)
        else:
            target = resolve_safe_path(EXPORTS_DIR, filename)
    except SecurityError as e:
        raise HTTPException(status_code=400, detail=str(e))

    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="Export file not found")

    return FileResponse(
        path=str(target),
        filename=filename,
        media_type="application/octet-stream"
    )


@router.get("/model/{model_id}")
def download_model_weights(model_id: str):
    """Downloads saved Keras model file (.keras)."""
    with get_db_connection() as conn:
        row = conn.execute("SELECT name, weights_path FROM models WHERE id = ?", (model_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Model not found")

        weights_path = resolve_storage_path(row["weights_path"])
        if not weights_path or not weights_path.exists():
            raise HTTPException(status_code=404, detail="Model weights file missing on disk")

        clean_name = f"{row['name'].replace(' ', '_')}_{model_id[:8]}.keras"
        return FileResponse(
            path=str(weights_path),
            filename=clean_name,
            media_type="application/octet-stream"
        )


@router.delete("/file/{filename}")
def delete_export_file(filename: str, project_id: Optional[str] = None):
    """Deletes an exported file from EXPORTS_DIR (or EXPORTS_DIR/{project_id}) and removes matching DB rows."""
    try:
        validate_safe_id(filename, "filename")
        if project_id:
            validate_safe_id(project_id, "project_id")
            scoped = resolve_safe_path(EXPORTS_DIR, f"{project_id}/{filename}")
            target = scoped if scoped.exists() and scoped.is_file() else resolve_safe_path(EXPORTS_DIR, filename)
        else:
            target = resolve_safe_path(EXPORTS_DIR, filename)
    except SecurityError as e:
        raise HTTPException(status_code=400, detail=str(e))

    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="Export file not found")

    target_resolved = target.resolve()
    try:
        target.unlink()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Could not delete file: {str(e)}")

    with get_db_connection() as conn:
        rows = conn.execute("SELECT id, name, file_path FROM exports").fetchall()
        ids_to_delete = []
        for r in rows:
            raw_fp = r["file_path"] or ""
            rp = resolve_storage_path(raw_fp)
            if rp is not None:
                try:
                    if rp.resolve() == target_resolved:
                        ids_to_delete.append(r["id"])
                        continue
                except OSError:
                    pass
            norm_fp = str(raw_fp).replace("\\", "/")
            if norm_fp.endswith(f"/exports/{filename}") or (r["name"] == filename and "/exports/" in norm_fp and norm_fp.split("/exports/", 1)[1] == filename):
                ids_to_delete.append(r["id"])
        if ids_to_delete:
            placeholders = ",".join("?" for _ in ids_to_delete)
            conn.execute(f"DELETE FROM exports WHERE id IN ({placeholders})", ids_to_delete)
            conn.commit()

    return {"message": f"Export file '{filename}' deleted successfully", "filename": filename}

