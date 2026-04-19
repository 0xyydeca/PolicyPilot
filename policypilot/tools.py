"""Policy search tools + safe calculator for reimbursement math."""

from __future__ import annotations

import ast
import operator
from decimal import Decimal, InvalidOperation

from langchain_core.tools import tool
from langchain_community.vectorstores import FAISS

_ALLOWED_BINOPS: dict[type[ast.operator], object] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}

_ALLOWED_UNARY: dict[type[ast.unaryop], object] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _to_decimal(node: ast.expr) -> Decimal:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            try:
                return Decimal(str(node.value))
            except InvalidOperation as e:
                raise ValueError("Invalid number") from e
        raise ValueError("Only numeric constants are allowed")
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARY:
        op = _ALLOWED_UNARY[type(node.op)]
        v = _to_decimal(node.operand)
        return Decimal(op(v))  # type: ignore[arg-type]
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
        left = _to_decimal(node.left)
        right = _to_decimal(node.right)
        op = _ALLOWED_BINOPS[type(node.op)]
        try:
            return Decimal(op(left, right))  # type: ignore[arg-type]
        except (InvalidOperation, ZeroDivisionError) as e:
            raise ValueError(str(e)) from e
    raise ValueError("Expression uses unsupported syntax; use + - * / and parentheses.")


def safe_calculate(expression: str) -> Decimal:
    """Evaluate a numeric expression with +, -, *, /, parentheses, and unary +/-."""
    tree = ast.parse(expression.strip(), mode="eval")
    if not isinstance(tree.body, ast.expr):
        raise ValueError("Invalid expression")
    return _to_decimal(tree.body)


def format_result(value: Decimal) -> str:
    """Human-readable decimal string without scientific notation for typical amounts."""
    s = format(value.normalize(), "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s or "0"


def make_policy_tools(vectorstore: FAISS):
    """Bind the FAISS store into LangChain tools for `create_agent`."""

    @tool
    def search_internal_docs(query: str) -> str:
        """Search bundled internal policy documents (FAISS) for relevant passages."""
        hits = vectorstore.similarity_search(query.strip(), k=4)
        blocks: list[str] = []
        for doc in hits:
            name = doc.metadata.get("source", "unknown")
            body = doc.page_content.strip()
            blocks.append(f"[{name}]\n{body}")
        if not blocks:
            return "No matching passages found."
        return "\n\n---\n\n".join(blocks)

    @tool
    def calculator(expression: str) -> str:
        """Evaluate arithmetic for reimbursement totals (+, -, *, /, parentheses)."""
        try:
            value = safe_calculate(expression)
            return format_result(value)
        except Exception as exc:  # noqa: BLE001
            return f"Error: {exc}"

    return [search_internal_docs, calculator]
