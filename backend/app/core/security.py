import ast
import builtins
import os
import tempfile
import threading
import zipfile
from pathlib import Path
from typing import List, Dict, Any, Optional, Set

from app.core import config as app_config


class SecurityError(Exception):
    """Raised for security-related policy violations."""
    pass


ALLOWED_CUSTOM_LAYER_IMPORTS: Set[str] = {
    "math",
    "numpy",
    "tensorflow",
    "keras",
    "typing",
    "functools",
}

FORBIDDEN_CUSTOM_LAYER_IDENTIFIERS: Set[str] = {
    "eval",
    "exec",
    "compile",
    "__import__",
    "open",
    "input",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
    "breakpoint",
    "exit",
    "quit",
    "memoryview",
}

FORBIDDEN_CUSTOM_LAYER_DUNDER_ATTRS: Set[str] = {
    "__subclasses__",
    "__bases__",
    "__mro__",
    "__globals__",
    "__builtins__",
    "__code__",
    "__closure__",
    "__dict__",
    "__loader__",
    "__spec__",
    "__import__",
    "__reduce__",
    "__reduce_ex__",
    "__getattribute__",
}

_MODEL_LOCKS_GUARD = threading.Lock()
_MODEL_LOCKS: Dict[str, threading.Lock] = {}


def validate_safe_id(value: str, field_name: str = "id") -> str:
    """Validates that an identifier is non-empty and free of path traversal characters."""
    if not isinstance(value, str) or not value.strip():
        raise SecurityError(f"Invalid {field_name}: value must not be empty")
    if "\x00" in value or "/" in value or "\\" in value or ".." in value or value.strip() == ".":
        raise SecurityError(f"Invalid {field_name}: contains forbidden path characters")
    return value


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def resolve_safe_path(base_dir: Path, relative_path: str) -> Path:
    """
    Safely resolves a relative path within a base directory, preventing path traversal.
    """
    if "\x00" in str(relative_path):
        raise SecurityError(f"Access denied: invalid null byte in path '{relative_path}'")
    base_resolved = base_dir.resolve()
    target_resolved = (base_dir / relative_path).resolve()

    if not _is_relative_to(target_resolved, base_resolved):
        raise SecurityError(f"Access denied: path traversal attempt detected for '{relative_path}'")

    return target_resolved


def resolve_allowed_input_path(raw_path: str, allowed_extensions: Optional[set] = None) -> Path:
    """
    Resolves an input path strictly within allowed roots (DATA_DIR, TEMP_DIR, and optional
    SIGNALML_ALLOWED_EXTRA_ROOTS), enforcing allowed file extensions and verifying the file exists.
    """
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError("Input file path is required")
    if "\x00" in raw_path:
        raise SecurityError("Access denied: null byte in input path")

    cleaned = raw_path.strip()
    allowed_roots: List[Path] = [
        app_config.DATA_DIR.resolve(),
        app_config.TEMP_DIR.resolve(),
    ]
    extra_roots_env = os.getenv("SIGNALML_ALLOWED_EXTRA_ROOTS", "")
    for entry in extra_roots_env.split(os.pathsep):
        entry_clean = entry.strip()
        if entry_clean:
            allowed_roots.append(Path(entry_clean).resolve())

    candidate = Path(cleaned)
    target: Optional[Path] = None

    if not candidate.is_absolute():
        safe_candidates: List[Path] = []
        for root in [app_config.DATA_DIR, app_config.TEMP_DIR]:
            try:
                cand = resolve_safe_path(root, cleaned)
                safe_candidates.append(cand)
                if cand.exists():
                    target = cand
                    break
            except SecurityError:
                continue

        if target is None:
            for root in allowed_roots:
                if root in (app_config.DATA_DIR.resolve(), app_config.TEMP_DIR.resolve()):
                    continue
                try:
                    cand = resolve_safe_path(root, cleaned)
                    safe_candidates.append(cand)
                    if cand.exists():
                        target = cand
                        break
                except SecurityError:
                    continue

        if target is None:
            if safe_candidates:
                target = safe_candidates[0]
            else:
                resolved_fallback = candidate.resolve()
                if any(_is_relative_to(resolved_fallback, root) for root in allowed_roots):
                    target = resolved_fallback
                else:
                    raise SecurityError(f"Access denied: path '{raw_path}' is outside allowed directories")
    else:
        resolved = candidate.resolve()
        if not any(_is_relative_to(resolved, root) for root in allowed_roots):
            raise SecurityError(f"Access denied: path '{raw_path}' is outside allowed directories")
        target = resolved

    effective_extensions = (
        (app_config.ALLOWED_DATA_EXTENSIONS | app_config.ALLOWED_ARCHIVE_EXTENSIONS)
        if allowed_extensions is None
        else allowed_extensions
    )
    if effective_extensions is not None:
        normalized_exts = {str(ext).lower() for ext in effective_extensions}
        if target.suffix.lower() not in normalized_exts:
            raise SecurityError(f"Access denied: file extension '{target.suffix}' is not allowed")

    if not target.exists() or not target.is_file():
        raise FileNotFoundError(f"Source file not found: {raw_path}")

    return target


def validate_custom_layer_code(code: str) -> None:
    """Validates custom Keras layer Python source using AST allowlists/denylists."""
    if not isinstance(code, str):
        raise ValueError("Custom layer code must be a string")
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise ValueError(f"Syntax error in custom layer code: {exc}") from exc

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root not in ALLOWED_CUSTOM_LAYER_IMPORTS:
                    raise SecurityError(f"Disallowed import '{alias.name}' in custom layer code")
                if alias.asname and alias.asname in FORBIDDEN_CUSTOM_LAYER_IDENTIFIERS:
                    raise SecurityError(f"Forbidden alias '{alias.asname}' in custom layer code")
        elif isinstance(node, ast.ImportFrom):
            if node.level != 0 or not node.module:
                raise SecurityError("Relative imports are not allowed in custom layer code")
            root = node.module.split(".", 1)[0]
            if root not in ALLOWED_CUSTOM_LAYER_IMPORTS:
                raise SecurityError(f"Disallowed import from '{node.module}' in custom layer code")
            for alias in node.names:
                if alias.asname and alias.asname in FORBIDDEN_CUSTOM_LAYER_IDENTIFIERS:
                    raise SecurityError(f"Forbidden alias '{alias.asname}' in custom layer code")
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_CUSTOM_LAYER_IDENTIFIERS:
                raise SecurityError(f"Forbidden identifier '{node.id}' in custom layer code")
        elif isinstance(node, ast.Attribute):
            attr = node.attr
            if attr in FORBIDDEN_CUSTOM_LAYER_DUNDER_ATTRS or attr in {
                "tb_frame",
                "tb_next",
                "gi_frame",
                "cr_frame",
                "ag_frame",
                "f_globals",
                "f_builtins",
                "f_locals",
                "f_back",
                "f_code",
            }:
                raise SecurityError(f"Forbidden attribute '{attr}' in custom layer code")
            if attr.startswith("__") and attr.endswith("__") and attr not in {
                "__init__",
                "__call__",
                "__repr__",
                "__str__",
                "__len__",
                "__getitem__",
                "__iter__",
                "__next__",
                "__name__",
                "__doc__",
                "__eq__",
                "__hash__",
                "__add__",
                "__sub__",
                "__mul__",
                "__truediv__",
                "__neg__",
                "__pos__",
            }:
                raise SecurityError(f"Forbidden dunder attribute '{attr}' in custom layer code")


def _restricted_import(
    name: str,
    globals: Optional[Dict[str, Any]] = None,
    locals: Optional[Dict[str, Any]] = None,
    fromlist: Any = (),
    level: int = 0,
) -> Any:
    if level != 0:
        raise SecurityError("Relative imports are not allowed in custom layer code")
    if not isinstance(name, str) or not name.strip():
        raise SecurityError("Invalid import name in custom layer code")
    root = name.split(".", 1)[0]
    if root not in ALLOWED_CUSTOM_LAYER_IMPORTS:
        raise SecurityError(f"Import of '{name}' is not allowed in custom layer code")
    return builtins.__import__(name, globals, locals, fromlist, level)


def build_restricted_builtins() -> Dict[str, Any]:
    """Returns a restricted __builtins__ dictionary for executing validated custom layer code."""
    safe_names = (
        "abs", "all", "any", "bool", "dict", "enumerate", "float", "int",
        "isinstance", "issubclass", "len", "list", "max", "min", "object",
        "pow", "property", "range", "round", "set", "slice", "sorted", "str",
        "sum", "super", "tuple", "type", "zip",
        "ValueError", "TypeError", "RuntimeError", "KeyError", "IndexError",
        "NotImplementedError", "Exception",
        "staticmethod", "classmethod", "print", "hasattr", "callable", "repr",
        "map", "filter", "reversed", "frozenset", "complex", "divmod",
        "chr", "ord", "format", "id", "hash", "next", "iter", "__build_class__",
    )
    restricted: Dict[str, Any] = {name: getattr(builtins, name) for name in safe_names}
    restricted["True"] = True
    restricted["False"] = False
    restricted["None"] = None
    restricted["__import__"] = _restricted_import
    return restricted


def safe_exec_custom_layer(code: str, scope: Dict[str, Any]) -> None:
    """Validates and executes custom layer code inside a restricted builtins sandbox."""
    allow_exec = os.getenv("SIGNALML_ALLOW_CUSTOM_LAYER_EXEC", "true").lower() in ("true", "1", "yes")
    if not allow_exec:
        raise SecurityError("Custom layer execution is disabled by SIGNALML_ALLOW_CUSTOM_LAYER_EXEC")
    validate_custom_layer_code(code)
    scope.setdefault("__name__", "custom_layer")
    scope["__builtins__"] = build_restricted_builtins()
    compiled = compile(code, "<custom_layer>", "exec")
    exec(compiled, scope)


def get_model_file_lock(model_id: str) -> threading.Lock:
    """Returns a per-model threading.Lock guarded by a process-wide meta-lock."""
    key = str(model_id)
    with _MODEL_LOCKS_GUARD:
        lock = _MODEL_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _MODEL_LOCKS[key] = lock
        return lock


def atomic_write_keras_model(model: Any, dest_path: Path) -> None:
    """Saves a Keras model to a temporary file in dest_path.parent and atomically replaces dest_path."""
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    suffix = dest.suffix if dest.suffix.lower() in (".keras", ".h5") else ".keras"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.stem}_", suffix=suffix, dir=str(dest.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        model.save(str(tmp_path))
        os.replace(str(tmp_path), str(dest))
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise


def extract_zip_safely(
    zip_path: Path,
    target_dir: Path,
    max_files: int = 1000,
    max_total_size: int = 250 * 1024 * 1024  # 250 MB uncompressed limit
) -> List[Dict[str, Any]]:
    """
    Safely extracts a ZIP file, preventing Zip Slip (path traversal) and Zip Bombs.
    Returns metadata list of extracted files.
    """
    target_resolved = target_dir.resolve()
    target_resolved.mkdir(parents=True, exist_ok=True)
    
    extracted_files = []
    total_size = 0
    file_count = 0

    with zipfile.ZipFile(zip_path, 'r') as archive:
        infolist = archive.infolist()
        
        if len(infolist) > max_files:
            raise SecurityError(f"Archive contains {len(infolist)} files, exceeding limit of {max_files}")

        for member in infolist:
            file_count += 1
            total_size += member.file_size
            
            if total_size > max_total_size:
                raise SecurityError(f"Extracted size exceeds safety limit of {max_total_size / (1024*1024):.1f} MB (possible zip bomb)")

            # Check for path traversal in filename
            filename = member.filename
            if filename.startswith("/") or filename.startswith("\\") or ".." in filename.split("/"):
                raise SecurityError(f"Malicious path in ZIP member: {filename}")

            destination_path = (target_resolved / filename).resolve()
            try:
                destination_path.relative_to(target_resolved)
            except ValueError:
                raise SecurityError(f"Zip Slip path traversal attempt: {filename}")

            if member.is_dir():
                destination_path.mkdir(parents=True, exist_ok=True)
            else:
                destination_path.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as source, open(destination_path, "wb") as target:
                    # Stream in 64KB chunks
                    while True:
                        chunk = source.read(65536)
                        if not chunk:
                            break
                        target.write(chunk)

                extracted_files.append({
                    "name": member.filename,
                    "rel_path": str(destination_path.relative_to(target_resolved)),
                    "abs_path": str(destination_path),
                    "size_bytes": member.file_size,
                })

    return extracted_files
