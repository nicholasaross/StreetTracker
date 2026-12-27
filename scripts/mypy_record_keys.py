"""mypy plugin: a record's field name is checked in ``.get()`` too.

mypy refuses ``row["trakc_id"]`` when ``row`` is a ``TypedDict`` without that
field, but it lets ``row.get("trakc_id")`` through. Most fields of a session
file are read with ``.get``, so a misspelt name there would read as "not in
this file" for ever. With this plugin mypy reports both. It is switched on in
``[tool.mypy]`` in ``pyproject.toml``. The types are in
``src/streettracker/common/records.py``.

Three things stay unchecked:

- a name that is only known when the code runs, ``row.get(name)`` (a constant's
  value is known);
- ``"trakc_id" in row``: mypy throws away what a plugin reports while it works
  out an ``in``;
- ``.get()`` on a type variable, in code for any kind of record, because mypy
  doesn't ask a plugin there. Give the row its bound first, as
  ``SessionInference._unchanged`` does: ``row: SnapRow = saved``.
"""

from __future__ import annotations

from collections.abc import Callable

from mypy.plugin import MethodContext, Plugin
from mypy.plugins.default import typed_dict_get_callback
from mypy.typeops import try_getting_str_literals_from_type
from mypy.types import Type, TypedDictType, get_proper_type


def _get(ctx: MethodContext) -> Type:
    record = get_proper_type(ctx.type)
    if isinstance(record, TypedDictType) and ctx.arg_types and ctx.arg_types[0]:
        for name in try_getting_str_literals_from_type(ctx.arg_types[0][0]) or []:
            if name not in record.items:
                ctx.api.msg.typeddict_key_not_found(record, name, ctx.args[0][0])
    return typed_dict_get_callback(ctx)


class RecordKeys(Plugin):
    def get_method_hook(self, fullname: str) -> Callable[[MethodContext], Type] | None:
        if fullname == "typing.Mapping.get":
            return _get
        return None


def plugin(version: str) -> type[Plugin]:
    return RecordKeys
