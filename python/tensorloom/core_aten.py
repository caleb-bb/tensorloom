"""Core-ATen capture through non-strict export (ref:DEC-core-aten-capture).

The module is exported once in eval mode and once in training mode. Each
program is decomposed to core ATen, except for the operators the registry
imports for its library ops, and converted in three steps:

1. every node becomes registry operations in one flat, ordered list, each
   tagged with the module call it came from;
2. consecutive operations of one module call are wrapped in a ``call`` region,
   recursively, so regions nest as the modules do;
3. the two modes are joined under a ``branch`` on the ``training`` primitive.

Nothing here matches primitives back into layers, and nothing falls back to
another capture method.
"""

import copy
import dataclasses
import inspect
import operator

import torch
from torch import fx
from torch.utils import _pytree as pytree

from .capture import signature, state_table, unroll_sequence, value_type, _convert
from .compiler import Diagnostic, REGISTRY

# Recurrent sequences are unrolled into their cell, as the FX method does.
SEQUENCES = {
    "aten.rnn_tanh.input": ("rnn_cell", {"nonlinearity": "tanh"}),
    "aten.rnn_relu.input": ("rnn_cell", {"nonlinearity": "relu"}),
    "aten.gru.input": ("gru_cell", {}),
    "aten.lstm.input": ("lstm_cell", {}),
}
CELLS = {
    "aten.rnn_tanh_cell.default": ("rnn_cell", {"nonlinearity": "tanh"}),
    "aten.rnn_relu_cell.default": ("rnn_cell", {"nonlinearity": "relu"}),
    "aten.gru_cell.default": ("gru_cell", {}),
    "aten.lstm_cell.default": ("lstm_cell", {}),
}
# Fused core operators that return a tuple where the library op returns its
# first component alone. Only that component may be read.
FIRST_OUTPUT = (
    "aten._native_batch_norm_legit_no_training.default",
    "aten.native_dropout.default",
)
MODE_NAMES = {False: "eval", True: "training"}


def kept_operators():
    """The ATen overloads that stay whole: the registry's library imports."""
    kept = []
    for rule in REGISTRY.values():
        if not rule["expansion"]:
            continue
        for mapping in rule["imports"]:
            if mapping.startswith("aten."):
                _, packet, overload = mapping.split(".")
                kept.append(getattr(getattr(torch.ops.aten, packet), overload))
    return kept


def decomposition_table():
    table = torch.export.default_decompositions()
    for op in kept_operators():
        if op in table:
            del table[op]
    return table


def capture_modes(own):
    """The modes to capture, the module's own mode first."""
    return [own, not own]


def module_calls(node):
    """The nested module calls a node ran in, outermost first, root excluded.

    Each is (call key, module path). Export gives a repeated call of one
    module its own key.
    """
    stack = node.meta.get("nn_module_stack") or {}
    return tuple((key, value[0]) for key, value in stack.items() if value[0] != "")


def output_names(spec):
    """Field names of dataclass and named-tuple outputs, with their place."""
    names = []

    def walk(node, path):
        kind, fields = _named(node)
        if kind:
            names.append(dict(path=path, kind=kind, fields=fields))
        for index, child in enumerate(node.children_specs):
            walk(child, path + [_child_key(node, index)])

    walk(spec, [])
    return names


def _named(spec):
    if spec.is_leaf():
        return None, None
    if dataclasses.is_dataclass(spec.type):
        return "dataclass", list(spec.context[0])
    if isinstance(spec.context, type) and hasattr(spec.context, "_fields"):
        return "namedtuple", list(spec.context._fields)
    return None, None


def _child_key(spec, index):
    kind, fields = _named(spec)
    if kind == "dataclass":
        return fields[index]
    if kind is None and isinstance(spec.context, list):
        return spec.context[index]
    return index


def _register_dataclasses(value):
    """Export only accepts dataclass outputs that are registered pytrees."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        if type(value) not in pytree.SUPPORTED_NODES:
            torch.export.register_dataclass(type(value))
        for field in dataclasses.fields(value):
            _register_dataclasses(getattr(value, field.name))
    elif isinstance(value, (tuple, list)):
        for item in value:
            _register_dataclasses(item)
    elif isinstance(value, dict):
        for item in value.values():
            _register_dataclasses(item)


def _bound_inputs(model, args, kwargs):
    """Top-level inputs in call order: (id, positional or keyword, example)."""
    bound = inspect.signature(model.forward).bind(*args, **kwargs)
    inputs = []
    for name, value in bound.arguments.items():
        kind = bound.signature.parameters[name].kind
        if kind is inspect.Parameter.VAR_POSITIONAL:
            inputs += [(f"{name}_{i}", "positional", v) for i, v in enumerate(value)]
        elif kind is inspect.Parameter.VAR_KEYWORD:
            inputs += [(key, "keyword", v) for key, v in value.items()]
        else:
            inputs.append(
                (name, "keyword" if name in kwargs else "positional", value)
            )
    return inputs


def _refs(value):
    if "ref" in value:
        yield value["ref"]
    for child in value.get("tuple", []):
        yield from _refs(child)
    for child in value.get("dict", {}).values():
        yield from _refs(child)


class _Mode:
    """One exported program as a flat list of tagged registry operations."""

    def __init__(self, program, inputs, state, params, buffers, mode, own):
        self.program = program
        self.mode = MODE_NAMES[mode]
        # A lifted constant belongs to one mode's program.
        self.constant_suffix = "" if own else ":" + self.mode
        self.state, self.params, self.buffers = state, params, buffers
        self.buckets = []  # one list of (calls, op) per node, in graph order
        self.bucket_of = {}
        self.refs = {}
        self.projections = {}  # getitem node -> (tuple-valued node, index)
        self.materialised = set()
        self.values = {}  # value id -> example value, for region input types
        self.components = {}  # structured input id -> (kind, [(key, component id)])
        self.types = {}
        self.result = None
        self._convert(inputs)

    # -- values ---------------------------------------------------------

    def type_of(self, ident):
        if ident not in self.types:
            if ident in self.components:
                # Built from the exported components, which carry the declared
                # dynamic dimensions; the example holds only concrete sizes.
                kind, children = self.components[ident]
                items = [(key, self.type_of(child)) for key, child in children]
                self.types[ident] = dict(
                    kind=kind,
                    items=dict(items) if kind == "dict" else [t for _, t in items],
                )
            else:
                self.types[ident] = value_type(_plain(self.values[ident]))
        return self.types[ident]

    def ref(self, node):
        if node in self.projections and node not in self.materialised:
            base, index = self.projections[node]
            self.materialised.add(node)
            calls = self.bucket_of[base][-1][0]
            self._emit(
                self.bucket_of[base],
                calls,
                node.name,
                "getitem",
                [self.ref(base)],
                {"index": index},
                node,
            )
            self.refs[node] = {"ref": node.name}
        return self.refs[node]

    def encode(self, value):
        if isinstance(value, fx.Node):
            return self.ref(value)
        if isinstance(value, (tuple, list)):
            whole = self._whole_tuple(value)
            if whole is not None:
                return self.ref(whole)
            return {"tuple": [self.encode(x) for x in value]}
        if isinstance(value, dict):
            return {"dict": {k: self.encode(x) for k, x in value.items()}}
        if value is None or isinstance(value, (bool, int, float, str)):
            return {"lit": value}
        raise Diagnostic("unsupported-value", repr(value))

    def _whole_tuple(self, items):
        """Every component of one tuple value, in order, is that value."""
        if not items or any(
            not isinstance(x, fx.Node) or x not in self.projections for x in items
        ):
            return None
        base = self.projections[items[0]][0]
        indexes = [self.projections[x][1] for x in items]
        same = all(self.projections[x][0] is base for x in items)
        size = len(base.meta["val"])
        return base if same and indexes == list(range(size)) else None

    def _emit(self, bucket, calls, ident, name, args, attrs, node, regions=None):
        op = dict(id=ident, op=name, args=args, attrs=attrs or {}, regions=regions or {})
        op["module"] = calls[-1][1] if calls else ""
        source = node.meta.get("stack_trace") if node is not None else None
        if source:
            op["source"] = source
        bucket.append((calls, op))
        return {"ref": ident}

    # -- nodes ----------------------------------------------------------

    def _convert(self, inputs):
        program = self.program
        specs = {s.arg.name: s for s in program.graph_signature.input_specs}
        leaves = self._input_leaves(inputs)
        lookup = {
            mapping: name
            for name, rule in REGISTRY.items()
            for mapping in rule["imports"]
        }
        for node in program.graph.nodes:
            bucket = []
            self.buckets.append(bucket)
            self.bucket_of[node] = bucket
            self.values[node.name] = node.meta.get("val")
            if node.op == "placeholder":
                self._placeholder(node, specs.get(node.name), leaves)
            elif node.op == "get_attr":
                value = program.graph_module
                for part in node.target.split("."):
                    value = getattr(value, part)
                if not isinstance(value, fx.GraphModule):
                    raise Diagnostic(
                        "unsupported-operation", "non-module get_attr", node.name
                    )
                self.refs[node] = value
            elif node.op == "output":
                flat = list(node.args[0])
                self.result = self._restore(program.call_spec.out_spec, iter(flat))
            elif node.op == "call_function":
                self._call(node, bucket, lookup)
            else:
                raise Diagnostic("unsupported-operation", node.op, node.name)

    def _input_leaves(self, inputs):
        """References to the tensors export flattened each input into."""
        root = []
        self.buckets.append(root)
        leaves = []

        def walk(ident, example, reference):
            self.values[ident] = example
            if isinstance(example, (tuple, list)):
                kind, children = "tuple", list(enumerate(example))
            elif isinstance(example, dict):
                kind, children = "dict", list(example.items())
            else:
                leaves.append((ident, reference))
                return
            self.components[ident] = (kind, [])
            for key, child in children:
                # Brackets occur in no graph input ID and no exported node
                # name, and the key's repr keeps distinct paths distinct.
                name = f"{ident}[{key!r}]"
                self.components[ident][1].append((key, name))
                walk(
                    name,
                    child,
                    self._emit(root, (), name, "getitem", [reference], {"index": key}, None),
                )

        for ident, _kind, example in inputs:
            walk(ident, example, {"ref": ident})
        return iter(leaves)

    def _placeholder(self, node, spec, leaves):
        kind = spec.kind.name
        if kind in ("PARAMETER", "BUFFER", "CONSTANT_TENSOR"):
            name = spec.target
            if name in self.params:
                self.refs[node] = self.state(name, self.params[name], "parameter")
            elif name in self.buffers:
                self.refs[node] = self.state(name, self.buffers[name], "buffer")
            else:
                self.refs[node] = self.state(
                    name + self.constant_suffix,
                    self.program.constants[name],
                    "constant",
                )
            self.values[self.refs[node]["ref"]] = node.meta.get("val")
        elif kind == "USER_INPUT":
            ident, reference = next(leaves)
            self.refs[node] = reference
            if node.meta.get("val") is not None:
                # The exported value carries the declared dynamic dimensions.
                self.values[ident] = node.meta["val"]
        else:
            raise Diagnostic("unsupported-capture", f"input kind {kind}", node.name)

    def _restore(self, spec, flat):
        """Export outputs are flat. Restore the public call's structure."""
        if spec.is_leaf():
            return self.encode(next(flat))
        kind, fields = _named(spec)
        children = spec.children_specs
        if all(child.is_leaf() for child in children) and kind != "dataclass":
            items = [next(flat) for _ in children]
            if isinstance(spec.context, list) and kind is None:
                return {"dict": dict(zip(spec.context, map(self.encode, items)))}
            return self.encode(items)
        items = [self._restore(child, flat) for child in children]
        if kind == "dataclass":
            return {"dict": dict(zip(fields, items))}
        if kind is None and isinstance(spec.context, list):
            return {"dict": dict(zip(spec.context, items))}
        return {"tuple": items}

    def _call(self, node, bucket, lookup):
        raw = str(node.target)
        ident = node.name
        calls = module_calls(node)

        def add(ident_, name, args, attrs=None, regions=None, source=None):
            return self._emit(bucket, calls, ident_, name, args, attrs, node, regions)

        if node.target is operator.getitem:
            base, index = node.args
            if str(base.target) in FIRST_OUTPUT:
                if index != 0:
                    raise Diagnostic(
                        "unsupported-operation",
                        f"output {index} of {base.target}",
                        ident,
                    )
                self.refs[node] = self.refs[base]
            elif isinstance(base.meta.get("val"), (tuple, list)):
                self.projections[node] = (base, index)
            else:
                raise Diagnostic(
                    "unsupported-operation",
                    "advanced Python indexing; use select/slice",
                    ident,
                )
            return
        if raw == "cond":
            predicate, left, right, operands = node.args
            regions = {}
            for key, body in (("true", self.refs[left]), ("false", self.refs[right])):
                values = [v.meta["val"] for v in operands]
                region = _convert(body, torch.nn.Module(), values, None)
                if region["state"]:
                    raise Diagnostic(
                        "unsupported-capture",
                        "conditional state must be lifted as operands",
                        ident,
                    )
                region.pop("capture", None)
                regions[key] = region
            # Router IDs must be unambiguous across the whole graph, and this
            # conditional appears once in each mode's arm.
            router = f"{ident}@{self.mode}"
            for key, region in regions.items():
                _qualify_routers(region, f"{router}/{key}")
            self.values[router] = node.meta.get("val")
            self.refs[node] = add(
                router,
                "branch",
                [self.encode(predicate)] + [self.encode(v) for v in operands],
                regions=regions,
            )
            return
        name = lookup.get(raw)
        if not name:
            raise Diagnostic("unsupported-operation", raw, ident)
        args, attrs = list(node.args), dict(node.kwargs)
        if raw in SEQUENCES:
            self.refs[node] = self._sequence(node, add, *SEQUENCES[raw])
            return
        if raw in CELLS:
            name, attrs = CELLS[raw][0], dict(CELLS[raw][1])
            x, hidden, *weights = args
            hidden = list(hidden) if isinstance(hidden, (tuple, list)) else [hidden]
            args = [x] + hidden + [w for w in weights if w is not None]
        elif raw == "aten._native_batch_norm_legit_no_training.default":
            x, weight, bias, mean, var, momentum, eps = args
            if weight is None or bias is None:
                raise Diagnostic(
                    "unsupported-operation",
                    "BatchNorm requires running state and affine bindings",
                    ident,
                )
            args = [x, mean, var, weight, bias]
            attrs = dict(training=False, momentum=momentum, eps=eps)
        elif raw == "aten.native_dropout.default":
            x, p, train = args
            args, attrs = [x], dict(p=p, training=bool(train))
        else:
            name, args, attrs = signature(name, raw, args, attrs, ident)
        if any(
            isinstance(v, (torch.dtype, torch.device, fx.Node)) for v in attrs.values()
        ):
            raise Diagnostic(
                "unsupported-operation", "nonportable keyword argument", ident
            )
        self.refs[node] = add(ident, name, [self.encode(x) for x in args], attrs)
        if raw in FIRST_OUTPUT:
            # The library operation returns the first component alone.
            self.values[ident] = node.meta["val"][0]

    def _sequence(self, node, add, cell, attrs):
        ident = node.name
        x, hidden, weights, biased, layers, _dropout, _train, both, batch_first = (
            node.args
        )
        if layers != 1 or both:
            raise Diagnostic(
                "unsupported-operation",
                "sequence capture supports one layer, one direction, no projection",
                ident,
            )
        shape = x.meta["val"].shape
        time = 1 if batch_first else 0
        if len(shape) != 3 or not isinstance(shape[time], int):
            raise Diagnostic(
                "unsupported-operation",
                "sequence input must have fixed rank three and length",
                ident,
            )
        hidden = list(hidden) if isinstance(hidden, (tuple, list)) else [hidden]
        return unroll_sequence(
            add,
            self.state,
            ident,
            cell,
            self.encode(x),
            shape[time],
            time,
            [self.encode(h) for h in hidden],
            None,
            [self.encode(w) for w in weights],
            attrs,
            None,
            nested=False,
        )

    # -- regions --------------------------------------------------------

    def region(self):
        """The mode's operations, nested by module call, and its free values."""
        flat = [item for bucket in self.buckets for item in bucket]
        consumers = {}
        for position, (_calls, op) in enumerate(flat):
            for arg in op["args"]:
                for ident in _refs(arg):
                    consumers.setdefault(ident, []).append(position)
        for ident in _refs(self.result):
            consumers.setdefault(ident, []).append(len(flat))

        def free(start, stop, result=None):
            defined = {flat[p][1]["id"] for p in range(start, stop)}
            names = []
            used = [arg for p in range(start, stop) for arg in flat[p][1]["args"]]
            # A value may reach the result without passing through an operation.
            for value in used + ([result] if result else []):
                for ident in _refs(value):
                    if ident not in defined and ident not in names:
                        names.append(ident)
            return names

        def build(start, stop, depth):
            ops = []
            position = start
            while position < stop:
                calls, op = flat[position]
                if len(calls) <= depth:
                    ops.append(op)
                    position += 1
                    continue
                call = calls[depth]
                end = position
                while (
                    end < stop
                    and len(flat[end][0]) > depth
                    and flat[end][0][depth] == call
                ):
                    end += 1
                ops += wrap(position, end, depth + 1, call)
                position = end
            return ops

        def wrap(start, stop, depth, call):
            key, path = call
            body = build(start, stop, depth)
            inputs = free(start, stop)
            outputs = [
                flat[p][1]["id"]
                for p in range(start, stop)
                if any(c < start or c >= stop for c in consumers.get(flat[p][1]["id"], []))
            ] or [body[-1]["id"]]
            region = dict(
                version=1,
                inputs=[dict(id=i, type=self.type_of(i)) for i in inputs],
                state=[],
                ops=body,
                result={"ref": outputs[0]}
                if len(outputs) == 1
                else {"tuple": [{"ref": o} for o in outputs]},
            )
            ident = outputs[0] if len(outputs) == 1 else f"call:{key}"
            ops = [
                dict(
                    id=ident,
                    op="call",
                    args=[{"ref": i} for i in inputs],
                    attrs={},
                    regions={"body": region},
                    module=path,
                )
            ]
            if len(outputs) > 1:
                ops += [
                    dict(
                        id=o,
                        op="getitem",
                        args=[{"ref": ident}],
                        attrs={"index": i},
                        regions={},
                        module=path,
                    )
                    for i, o in enumerate(outputs)
                ]
            return ops

        return build(0, len(flat), 0), free(0, len(flat), self.result)


def _qualify_routers(region, prefix):
    """Give every router nested in ``region`` an ID no other region repeats."""
    renamed = {}
    for op in region["ops"]:
        op["args"] = [_renamed(arg, renamed) for arg in op["args"]]
        if op["op"] in ("branch", "loop"):
            ident = f"{prefix}/{op['id']}"
            renamed[op["id"]] = ident
            op["id"] = ident
            for key, nested in op["regions"].items():
                _qualify_routers(nested, f"{ident}/{key}")
    region["result"] = _renamed(region["result"], renamed)


def _renamed(value, names):
    if "ref" in value:
        return {"ref": names.get(value["ref"], value["ref"])}
    if "tuple" in value:
        return {"tuple": [_renamed(v, names) for v in value["tuple"]]}
    if "dict" in value:
        return {"dict": {k: _renamed(v, names) for k, v in value["dict"].items()}}
    return value


def _isolated(value, copies):
    """A copy of an input structure; tensors that alias still alias."""
    if isinstance(value, torch.Tensor):
        if id(value) not in copies:
            copies[id(value)] = value.detach().clone()
        return copies[id(value)]
    if isinstance(value, dict):
        return {k: _isolated(v, copies) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        items = [_isolated(v, copies) for v in value]
        if hasattr(value, "_fields"):
            return type(value)(*items)
        return type(value)(items)
    return value


def _plain(value):
    if isinstance(value, list):
        return tuple(_plain(v) for v in value)
    if isinstance(value, tuple):
        return tuple(_plain(v) for v in value)
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    return value


def _export(model, args, kwargs, dynamic_shapes):
    with torch.random.fork_rng():
        program = torch.export.export(
            model, args, kwargs or None, dynamic_shapes=dynamic_shapes, strict=False
        )
        return program.run_decompositions(decomposition_table())


def capture_core_aten(module, examples, kwargs, dynamic_shapes):
    kwargs = dict(kwargs or {})
    own = module.training
    with torch.random.fork_rng(), torch.no_grad():
        # This run may write its inputs. The caller's examples stay untouched.
        probe_args, probe_kwargs = _isolated((examples, kwargs), {})
        _register_dataclasses(copy.deepcopy(module)(*probe_args, **probe_kwargs))
    inputs = _bound_inputs(module, examples, kwargs)
    graph = dict(
        version=1,
        inputs=[],
        state=[],
        ops=[],
        result=None,
        capture={"method": "core_aten", "training": own},
    )
    state, params, buffers = state_table(module, graph["state"])
    modes = {}
    for mode in capture_modes(own):
        model = copy.deepcopy(module).train(mode) if mode != own else module
        program = _export(copy.deepcopy(model), examples, kwargs, dynamic_shapes)
        writes = [
            s for s in program.graph_signature.output_specs if s.kind.name != "USER_OUTPUT"
        ]
        if writes:
            # Until TL-36 the other mode may write buffers; the module's own
            # mode is then captured alone. No other write is tolerated.
            if mode != own and all(s.kind.name == "BUFFER_MUTATION" for s in writes):
                continue
            raise Diagnostic(
                "unsupported-mutation",
                f"core_aten: the {MODE_NAMES[mode]} graph writes "
                + ", ".join(f"{s.target} ({s.kind.name.lower()})" for s in writes)
                + "; buffer and input mutation need TL-36",
            )
        modes[mode] = _Mode(program, inputs, state, params, buffers, mode, mode == own)
    first = modes[own]
    graph["inputs"] = [dict(id=i, type=first.type_of(i)) for i, _kind, _ in inputs]
    graph["capture"]["modes"] = [MODE_NAMES[m] for m in sorted(modes)]
    graph["capture"]["inputs"] = [dict(id=i, kind=kind) for i, kind, _ in inputs]
    graph["capture"]["output_names"] = output_names(first.program.call_spec.out_spec)
    graph["constraints"] = {}
    for symbol, bounds in first.program.range_constraints.items():
        entry = {}
        for key, bound in (("min", bounds.lower), ("max", bounds.upper)):
            if str(bound) not in ("int_oo", "-int_oo", "oo", "-oo"):
                entry[key] = int(bound)
        graph["constraints"][str(symbol)] = entry
    for key, spec in (
        ("input_spec", first.program.call_spec.in_spec),
        ("output_spec", first.program.call_spec.out_spec),
    ):
        try:
            graph["capture"][key] = pytree.treespec_dumps(spec)
        except NotImplementedError:
            # PyTorch cannot serialise specs of unregistered named classes.
            # Their field names are in capture.output_names.
            pass
    regions = {mode: converted.region() for mode, converted in modes.items()}
    if len(modes) == 1:
        graph["ops"], _free = regions[own]
        graph["result"] = first.result
        return graph
    operands = []
    for mode in sorted(modes):
        for ident in regions[mode][1]:
            if ident not in operands:
                operands.append(ident)
    types = {}
    for mode in modes:
        for ident in regions[mode][1]:
            types.setdefault(ident, modes[mode].type_of(ident))
    arms = {
        "true" if mode else "false": dict(
            version=1,
            inputs=[dict(id=i, type=types[i]) for i in operands],
            state=[],
            ops=regions[mode][0],
            result=modes[mode].result,
        )
        for mode in modes
    }
    graph["ops"] = [
        dict(id="capture:training", op="training", args=[], attrs={}, regions={}),
        dict(
            id="capture:mode",
            op="branch",
            args=[{"ref": "capture:training"}] + [{"ref": i} for i in operands],
            attrs={},
            regions=arms,
        ),
    ]
    graph["result"] = {"ref": "capture:mode"}
    return graph
