from typing import Any, Dict, List, Optional
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from app.core.responses import SafeJSONResponse
from app.services.analysis_service import AnalysisService


router = APIRouter(
    prefix="/api/analysis",
    tags=["Cluster Analysis & Pivot"],
    default_response_class=SafeJSONResponse,
)


class PivotRequest(BaseModel):
    row_cols: List[str] = Field(default_factory=lambda: ["cluster_label"])
    col_col: Optional[str] = None
    value_col: Optional[str] = None
    agg: str = Field(default="count")
    filters: Optional[Dict[str, List[Any]]] = None
    exclude_filters: Optional[Dict[str, List[Any]]] = None


@router.get("/clusterings/{project_id}", response_class=SafeJSONResponse)
def list_analysis_clusterings(project_id: str):
    """Lists saved clustering runs for a project with dataset metadata and sample counts."""
    try:
        return AnalysisService.list_project_clusterings(project_id)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/clustering/{clustering_id}/schema", response_class=SafeJSONResponse)
def get_clustering_analysis_schema(clustering_id: str):
    """
    Returns column schema, types, distinct values, and metadata for the
    sample_id-aligned clustering analysis table.
    """
    try:
        table = AnalysisService.get_clustering_analysis_table(clustering_id)
        return {
            "clustering_id": table["clustering_id"],
            "project_id": table["project_id"],
            "source_type": table["source_type"],
            "source_id": table["source_id"],
            "dataset_id": table["dataset_id"],
            "dataset_name": table["dataset_name"],
            "algorithm": table["algorithm"],
            "run_kind": table.get("run_kind", "standard"),
            "parent_clustering_id": table.get("parent_clustering_id"),
            "root_clustering_id": table.get("root_clustering_id"),
            "parent_clusters": table.get("parent_clusters", []),
            "hierarchy_depth": table.get("hierarchy_depth", 0),
            "label_prefix": table.get("label_prefix"),
            "cluster_label_map": table.get("cluster_label_map", {}),
            "lineage": table.get("lineage", {}),
            "reduction_method": table["reduction_method"],
            "created_at": table["created_at"],
            "num_samples": table["num_samples"],
            "params": table["params"],
            "metrics": table["metrics"],
            "default_row_cols": table["default_row_cols"],
            "categorical_columns": table["categorical_columns"],
            "numeric_columns": table["numeric_columns"],
            "columns": table["columns"],
        }
    except HTTPException:
        raise
    except (ValueError, FileNotFoundError) as e:
        status = 404 if "not found" in str(e).lower() else 400
        raise HTTPException(status_code=status, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/clustering/{clustering_id}/rows", response_class=SafeJSONResponse)
def get_clustering_analysis_rows(
    clustering_id: str,
    limit: Optional[int] = Query(default=None, ge=1, le=50000),
    offset: int = Query(default=0, ge=0),
    columns: Optional[str] = Query(default=None, description="Optional comma-separated column names"),
):
    """
    Returns the sample_id-aligned analysis rows for a clustering run,
    with optional pagination and column projection.
    """
    try:
        table = AnalysisService.get_clustering_analysis_table(clustering_id)
        all_rows = table["rows"]
        total_rows = len(all_rows)

        if limit is not None:
            sliced_rows = all_rows[offset : offset + limit]
        else:
            sliced_rows = all_rows[offset:] if offset > 0 else all_rows

        all_col_names = [c["name"] for c in table["columns"]]
        selected_cols = all_col_names
        if columns:
            req = [c.strip() for c in columns.split(",") if c.strip()]
            valid_set = set(all_col_names)
            invalid = [c for c in req if c not in valid_set]
            if invalid:
                raise ValueError(f"Unknown column(s): {', '.join(invalid)}")
            selected_cols = req
            sliced_rows = [{c: r.get(c) for c in selected_cols} for r in sliced_rows]

        return {
            "clustering_id": table["clustering_id"],
            "algorithm": table["algorithm"],
            "dataset_name": table["dataset_name"],
            "total_rows": total_rows,
            "offset": offset,
            "limit": limit,
            "columns": selected_cols,
            "schema": table["columns"],
            "rows": sliced_rows,
        }
    except HTTPException:
        raise
    except (ValueError, FileNotFoundError) as e:
        status = 404 if "not found" in str(e).lower() else 400
        raise HTTPException(status_code=status, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/clustering/{clustering_id}/pivot", response_class=SafeJSONResponse)
def compute_clustering_pivot(clustering_id: str, payload: PivotRequest):
    """
    Computes a multi-column pivot / cross-tab table with exact sample-level
    aggregations, missing value handling, and row/column/grand totals.
    """
    try:
        return AnalysisService.compute_pivot_table(
            clustering_id=clustering_id,
            row_cols=payload.row_cols,
            col_col=payload.col_col,
            value_col=payload.value_col,
            agg=payload.agg,
            filters=payload.filters,
            exclude_filters=payload.exclude_filters,
        )
    except HTTPException:
        raise
    except (ValueError, FileNotFoundError) as e:
        status = 404 if "not found" in str(e).lower() else 400
        raise HTTPException(status_code=status, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
