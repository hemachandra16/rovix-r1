"""
backend/tools/math_tool.py

Safe robotics math execution tool.

Handles:
- Matrix operations (numpy)
- Symbolic math / algebra (sympy)
- Inverse / forward kinematics (sympy)
- Vector math and algebra
- Equation solving

Security: only numpy and sympy are allowed in the execution sandbox.
"""

import logging
import re
import ast
import numpy as np

logger = logging.getLogger("rovix.math_tool")

# Safe symbols available in the sandboxed eval
_SAFE_GLOBALS: dict = {"__builtins__": {}}
_SAFE_LOCALS: dict = {
    "np":    np,
    "array": np.array,
    "matrix": np.array,
    "dot":   np.dot,
    "inv":   np.linalg.inv,
    "det":   np.linalg.det,
    "norm":  np.linalg.norm,
    "cross": np.cross,
    "eye":   np.eye,
    "zeros": np.zeros,
    "ones":  np.ones,
    "linspace": np.linspace,
    "sin":   np.sin,
    "cos":   np.cos,
    "tan":   np.tan,
    "pi":    np.pi,
    "sqrt":  np.sqrt,
    "exp":   np.exp,
    "log":   np.log,
}

# Lazily import sympy so startup stays fast
_sympy = None

def _get_sympy():
    global _sympy
    if _sympy is None:
        import sympy
        _sympy = sympy
    return _sympy


# ------------------------------------------------------------------ #
#  Input Normalization
# ------------------------------------------------------------------ #

def normalize_math_query(query: str) -> str:
    """
    Normalize a math query before execution.

    Steps:
    1. Replace line breaks with spaces
    2. Collapse duplicate whitespace
    3. Canonicalize matrices split across lines into [[...],[...]] format

    Example:
        Input:  "find det of [[4, 2, 1],\\n [0, 3, -1],\\n [2, 5, 2]]"
        Output: "find det of [[4,2,1],[0,3,-1],[2,5,2]]"
    """
    # Replace all line break variants with a single space
    query = query.replace("\r\n", " ").replace("\n", " ").replace("\r", " ")
    # Collapse multiple spaces
    query = re.sub(r"\s+", " ", query).strip()
    # Compact spaces inside brackets (cosmetic, helps parser)
    query = re.sub(r"\[\s+", "[", query)
    query = re.sub(r"\s+\]", "]", query)
    query = re.sub(r",\s+", ",", query)
    return query


def _extract_matrix(query: str):
    """
    Extract the first [[...]] matrix literal from query string.
    Returns a Python list-of-lists or None.
    """
    mat_match = re.search(r"(\[\[.*?\]\])", query)
    if mat_match:
        try:
            matrix = ast.literal_eval(mat_match.group(1))
            return matrix
        except (ValueError, SyntaxError):
            pass
    return None


# ------------------------------------------------------------------ #
#  Public API
# ------------------------------------------------------------------ #

def execute_math(query: str) -> str:
    """
    Normalize → interpret → compute a math expression from natural language.

    Returns a numeric result string, or "" if no computation was possible.
    """
    # Always normalize first (fixes multi-line matrix inputs)
    query = normalize_math_query(query)
    logger.info(f"[MATH] Normalized query: {query[:120]!r}")

    # --- Strategy 1: Direct matrix operations (det, inv, etc.) ---
    matrix_result = _try_matrix_ops(query)
    if matrix_result is not None:
        logger.info(f"[MATH] matrix op result: {matrix_result}")
        return matrix_result

    # --- Strategy 2: Try to extract and eval a direct numeric expression ---
    numeric_result = _try_numeric_eval(query)
    if numeric_result is not None:
        logger.info(f"[MATH] numeric eval: {numeric_result}")
        return numeric_result

    # --- Strategy 3: Symbolic / sympy extraction ---
    symbolic_result = _try_symbolic(query)
    if symbolic_result is not None:
        logger.info(f"[MATH] symbolic result: {symbolic_result[:80]}")
        return symbolic_result

    logger.info("[MATH] no direct computation extracted")
    return ""


# ------------------------------------------------------------------ #
#  Internal strategies
# ------------------------------------------------------------------ #

def _try_matrix_ops(query: str) -> str | None:
    """
    Detect and execute matrix operations directly:
    - determinant
    - inverse / adjugate
    - transpose
    - eigenvalues
    - matrix multiplication
    """
    q_lower = query.lower()
    matrix = _extract_matrix(query)

    if matrix is None:
        return None     # No matrix literal found — skip

    try:
        np_mat = np.array(matrix, dtype=float)
    except (ValueError, TypeError):
        return None

    # Determinant
    if any(kw in q_lower for kw in ["det", "determinant"]):
        result = np.linalg.det(np_mat)
        # Round to avoid floating point noise (e.g. 34.00000000000001 → 34)
        result = round(result, 6)
        if result == int(result):
            result = int(result)
        logger.info(f"[MATH] det = {result}")
        return str(result)

    # Inverse
    if any(kw in q_lower for kw in ["inverse", "inv("]):
        try:
            result = np.linalg.inv(np_mat)
            return f"Inverse matrix:\n{np.array2string(result, precision=4, suppress_small=True)}"
        except np.linalg.LinAlgError:
            return "Matrix is singular — inverse does not exist."

    # Eigenvalues
    if any(kw in q_lower for kw in ["eigen", "eigenvalue", "eigenvalues"]):
        vals, vecs = np.linalg.eig(np_mat)
        return (
            f"Eigenvalues: {[round(v.real, 4) for v in vals]}\n"
            f"Eigenvectors:\n{np.array2string(vecs.real, precision=4, suppress_small=True)}"
        )

    # Transpose
    if "transpose" in q_lower:
        result = np_mat.T
        return f"Transpose:\n{np.array2string(result, suppress_small=True)}"

    # Matrix multiplication (two matrices present)
    all_matrices = re.findall(r"(\[\[.*?\]\])", query)
    if len(all_matrices) >= 2 and any(kw in q_lower for kw in ["multipl", "dot", "product"]):
        try:
            m1 = np.array(ast.literal_eval(all_matrices[0]), dtype=float)
            m2 = np.array(ast.literal_eval(all_matrices[1]), dtype=float)
            result = np.dot(m1, m2)
            return f"Matrix product:\n{np.array2string(result, precision=4, suppress_small=True)}"
        except Exception:
            pass

    return None     # Matrix found but no matching operation


def _try_numeric_eval(query: str) -> str | None:
    """Try to eval a plain numeric / numpy expression embedded in the query."""
    # Extract content inside ```...``` or bare expressions
    code_match = re.search(r"```(?:python|math)?\s*(.*?)```", query, re.DOTALL)
    if code_match:
        code = code_match.group(1).strip()
    else:
        # Look for lines that look like expressions: contain =, [, (, numbers
        lines = [
            ln.strip() for ln in query.splitlines()
            if re.search(r"[\[\(0-9]", ln) and len(ln) < 200
        ]
        code = "\n".join(lines) if lines else None

    if not code:
        return None

    try:
        locals_copy = dict(_SAFE_LOCALS)
        exec(code, _SAFE_GLOBALS, locals_copy)  # noqa: S102
        result_lines = []
        for key, val in locals_copy.items():
            if key not in _SAFE_LOCALS and not key.startswith("_"):
                result_lines.append(f"{key} = {val}")
        if result_lines:
            return "Computation result:\n" + "\n".join(result_lines)
    except Exception:
        pass
    return None


def _try_symbolic(query: str) -> str | None:
    """Try sympy-based symbolic computation on simple algebra patterns."""
    sp = _get_sympy()
    q_lower = query.lower()

    # Equation solving
    if any(kw in q_lower for kw in ["solve", "roots of", "find x", "equation"]):
        eq_match = re.search(r"solve[:\s]+(.+?)(?:\.|$)", query, re.IGNORECASE)
        if eq_match:
            expr_str = eq_match.group(1).strip()
            try:
                expr_str = expr_str.replace("^", "**")
                x = sp.Symbol("x")
                expr = sp.sympify(expr_str)
                solutions = sp.solve(expr, x)
                return f"Solutions for x:\n{solutions}"
            except Exception:
                pass

    return None


# ------------------------------------------------------------------ #
#  Math keyword detector (used by pipeline routing)
# ------------------------------------------------------------------ #

MATH_KEYWORDS = [
    "calculate", "compute", "matrix", "determinant", "inverse kinematics",
    "forward kinematics", "solve equation", "solve for", "robotics math",
    "algebra", "vector", "cross product", "dot product", "eigenvalue",
    "jacobian matrix", "rotation matrix", "transformation matrix",
    "integral", "derivative", "differentiate", "integrate",
    "numpy array", "multiply matrices", "transpose", "norm of",
]


def is_math_query(text: str) -> bool:
    """Return True if the query looks like a math/calculation request."""
    lower = text.lower()
    return any(kw in lower for kw in MATH_KEYWORDS)
