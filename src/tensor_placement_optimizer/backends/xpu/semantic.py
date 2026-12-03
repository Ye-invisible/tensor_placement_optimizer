from __future__ import annotations

from collections.abc import Mapping

from ...model import KernelSpec, TensorSpec


class UnsupportedKernel(ValueError):
    pass


def build_semantic_program(
    kernel: KernelSpec,
    tensors: Mapping[str, TensorSpec],
    *,
    preserve_axis_names: bool = False,
):
    """Lower the first validated public kernel contract to XPU semantic IR."""
    if kernel.operation in {"gelu", "silu", "relu"}:
        return _build_pointwise_program(
            kernel, tensors, preserve_axis_names=preserve_axis_names
        )
    if kernel.operation not in {"matmul", "linear"}:
        raise UnsupportedKernel(f"unsupported XPU operation {kernel.operation!r}")
    if len(kernel.inputs) != 2 or len(kernel.outputs) != 1:
        raise UnsupportedKernel("XPU matmul requires two inputs and one output")

    activation = tensors[kernel.inputs[0]]
    weight = tensors[kernel.inputs[1]]
    output = tensors[kernel.outputs[0]]
    if any(tensor.dtype != "bf16" for tensor in (activation, weight, output)):
        raise UnsupportedKernel("the validated XPU matmul path requires BF16 tensors")
    if any(len(tensor.shape) != 2 for tensor in (activation, weight, output)):
        raise UnsupportedKernel("the validated XPU matmul path requires rank-two tensors")

    m, k = (extent for _axis, extent in activation.shape)
    out_m, n = (extent for _axis, extent in output.shape)
    weight_extents = tuple(extent for _axis, extent in weight.shape)
    if out_m != m:
        raise UnsupportedKernel("matmul activation and output row counts disagree")
    parameter_nk = weight.role == "parameter" or kernel.operation == "linear"
    if weight_extents == (n, k) and parameter_nk:
        orientation = "nk"
        weight_shape = weight.shape if preserve_axis_names else (("N", n), ("K", k))
    elif weight_extents == (k, n):
        orientation = "kn"
        weight_shape = weight.shape if preserve_axis_names else (("K", k), ("N", n))
    elif weight_extents == (n, k):
        orientation = "nk"
        weight_shape = weight.shape if preserve_axis_names else (("N", n), ("K", k))
    else:
        raise UnsupportedKernel("matmul weight shape is neither KxN nor NxK")

    from xpu_roofline.ir.semantic import SemanticProgram
    from xpu_roofline.ir.tensor_view import TensorView
    from xpu_roofline.patterns.dense_semantics import dense_contraction_from_views

    def view(tensor: TensorSpec, shape, role: str):
        return TensorView(
            tensor.id,
            0,
            tensor.dtype,
            shape,
            shape,
            shape,
            tuple((axis, 0) for axis, _extent in shape),
            "contiguous",
            role,
        )

    activation_shape = (
        activation.shape if preserve_axis_names else (("M", m), ("K", k))
    )
    output_shape = output.shape if preserve_axis_names else (("M", m), ("N", n))
    activation_view = view(activation, activation_shape, "activation")
    weight_role = "parameter" if weight.role == "parameter" else "activation"
    weight_view = view(weight, weight_shape, weight_role)
    output_view = view(output, output_shape, "output")
    operation = dense_contraction_from_views(
        kernel.id,
        activation_view,
        weight_view,
        output_view,
        weight_orientation=orientation,
    )
    program = SemanticProgram(
        kernel.id,
        (operation,),
        (),
        root_values=(activation_view, weight_view),
        result_values=(output.id,),
    )
    program.validate()
    return program


def _build_pointwise_program(
    kernel: KernelSpec,
    tensors: Mapping[str, TensorSpec],
    *,
    preserve_axis_names: bool = False,
):
    if len(kernel.inputs) != 1 or len(kernel.outputs) != 1:
        raise UnsupportedKernel("XPU pointwise operation requires one input and one output")
    source = tensors[kernel.inputs[0]]
    output = tensors[kernel.outputs[0]]
    if source.dtype != "bf16" or output.dtype != "bf16":
        raise UnsupportedKernel("the validated XPU pointwise path requires BF16 tensors")
    if tuple(extent for _axis, extent in source.shape) != tuple(
        extent for _axis, extent in output.shape
    ):
        raise UnsupportedKernel("pointwise input and output shapes disagree")

    from xpu_roofline.ir.semantic import SemanticProgram
    from xpu_roofline.ir.tensor_view import TensorView
    from xpu_roofline.patterns.elementwise_semantics import pointwise_from_views

    shape = (
        source.shape if preserve_axis_names
        else tuple(
            (f"D{index}", extent)
            for index, (_axis, extent) in enumerate(source.shape)
        )
    )

    def view(tensor: TensorSpec, role: str):
        return TensorView(
            tensor.id,
            0,
            tensor.dtype,
            shape,
            shape,
            shape,
            tuple((axis, 0) for axis, _extent in shape),
            "contiguous",
            role,
        )

    source_view = view(source, "activation")
    output_view = view(output, "output")
    operations_per_element = {"relu": 1, "gelu": 5, "silu": 5}[kernel.operation]
    operation = pointwise_from_views(
        kernel.id,
        (source_view,),
        output_view,
        operations_per_element=operations_per_element,
        performance_key=f"elementwise.{kernel.operation}",
    )
    program = SemanticProgram(
        kernel.id,
        (operation,),
        (),
        root_values=(source_view,),
        result_values=(output.id,),
    )
    program.validate()
    return program
