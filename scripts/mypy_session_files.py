"""mypy plugin: two mistakes with session files that mypy alone lets through.

It is switched on in ``[tool.mypy]`` in ``pyproject.toml``. The types are in
``src/streettracker/common/records.py``.

**A misspelt field in** ``.get()``. mypy refuses ``row["trakc_id"]`` when
``row`` is a ``TypedDict`` without that field, but it lets
``row.get("trakc_id")`` through. Most fields of a session file are read with
``.get``, so a misspelt name there would read as "not in this file" for ever.
Three things stay unchecked:

- a name that is only known when the code runs, ``row.get(name)`` (a constant's
  value is known);
- ``"trakc_id" in row``: mypy throws away what a plugin reports while it works
  out an ``in``;
- ``.get()`` on a type variable, in code for any kind of record, because mypy
  doesn't ask a plugin there. Give the row its bound first:
  ``row: SnapRow = saved``.

**A session file read or written past its type.** The path of a session file
says what the file holds, but to the plain functions of ``common/fileio.py`` it
is a path like any other: ``read_json(files.alpr)`` could be anything, and
``atomic_write_json(files.alpr, ...)`` takes anything.
"""

from __future__ import annotations

from collections.abc import Callable

from mypy.nodes import NameExpr
from mypy.plugin import FunctionContext, MethodContext, Plugin
from mypy.plugins.default import typed_dict_get_callback
from mypy.typeops import try_getting_str_literals_from_type
from mypy.types import Instance, Type, TypedDictType, flatten_nested_unions, get_proper_type

_FILEIO = "streettracker.common.fileio"
_TYPED_PATHS = {f"{_FILEIO}.JsonFile", f"{_FILEIO}.JsonLines"}
_PLAIN_FUNCTIONS = {
    f"{_FILEIO}.{name}"
    for name in ("read_json", "require_json", "atomic_write_json", "atomic_write_text")
}


def _get(ctx: MethodContext) -> Type:
    record = get_proper_type(ctx.type)
    if isinstance(record, TypedDictType) and ctx.arg_types and ctx.arg_types[0]:
        for name in try_getting_str_literals_from_type(ctx.arg_types[0][0]) or []:
            if name not in record.items:
                ctx.api.msg.typeddict_key_not_found(record, name, ctx.args[0][0])
    return typed_dict_get_callback(ctx)


def _plain_function(ctx: FunctionContext) -> Type:
    path = ctx.args[0][0] if ctx.args and ctx.args[0] else None
    # The typed paths' own methods hand themselves over.
    if path is not None and not (isinstance(path, NameExpr) and path.name == "self"):
        for kind in map(get_proper_type, flatten_nested_unions([ctx.arg_types[0][0]])):
            if isinstance(kind, Instance) and kind.type.fullname in _TYPED_PATHS:
                ctx.api.fail("This path knows what its file holds: use its own methods", path)
    return ctx.default_return_type


class SessionFileChecks(Plugin):
    def get_method_hook(self, fullname: str) -> Callable[[MethodContext], Type] | None:
        return _get if fullname == "typing.Mapping.get" else None

    def get_function_hook(self, fullname: str) -> Callable[[FunctionContext], Type] | None:
        return _plain_function if fullname in _PLAIN_FUNCTIONS else None


def plugin(version: str) -> type[Plugin]:
    return SessionFileChecks
