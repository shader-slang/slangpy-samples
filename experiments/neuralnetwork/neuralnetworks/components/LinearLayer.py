# SPDX-License-Identifier: Apache-2.0

from ..basetypes import (
    IModel,
    Real,
    ArrayKind,
    RealArray,
    SlangType,
    Auto,
    AutoSettable,
    resolve_auto,
)

from slangpy import Module, Tensor, CoopVecMatrixLayout, Feature

from typing import cast, Any
import numpy as np
import math


class LinearLayer(IModel):
    """
    Represents a linear neural network layer, i.e. a matrix-vector multiply/add A * x + b

    Takes an input with num_inputs elements, and returns num_outputs elements.
    Currently implemented for plain arrays and CoopVec, the latter using hardware-assisted
    matrix multiplies.

    Due to limitations with atomics, dtype must be float if array inputs are used.
    Due to limitations with current CoopVec implementations, dtype must be half if
    CoopVec inputs are used.

    Don't use model_params directly, as the parameter tensors may be in a hardware-specific
    layout if CoopVec is used. Instad, use get_weights or get_biases to get the weights
    and biases as a row-major numpy array.
    """

    def __init__(
        self,
        num_inputs: AutoSettable[int],
        num_outputs: int,
        dtype: AutoSettable[Real] = Auto,
        use_coopvec: AutoSettable[bool] = Auto,
    ):
        super().__init__()

        self.num_outputs = num_outputs
        self._num_inputs = num_inputs
        self._dtype = dtype
        self._use_coopvec = use_coopvec

    @property
    def stored_outputs(self) -> int:
        """
        Number of rows stored for weights and biases. With CoopVec this is padded to at least 4,
        as D3D12 requires all CoopVec matrix dimensions to be >= 4. Padded rows stay zero.
        """
        return max(self.num_outputs, 4) if self.use_coopvec else self.num_outputs

    def _pad_rows(self, a: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        pad = self.stored_outputs - a.shape[0]
        if pad == 0:
            return a
        return np.concatenate([a, np.zeros((pad,) + a.shape[1:], dtype=a.dtype)], axis=0)

    def _to_coopvec_layout(
        self, device: Any, weights_np: np.ndarray[Any, Any]
    ) -> np.ndarray[Any, Any]:
        layout = CoopVecMatrixLayout.training_optimal
        desc = device.create_coop_vec_matrix_desc(
            rows=self.stored_outputs,
            cols=self.num_inputs,
            layout=layout,
            element_type=self.dtype.sgl(),
        )
        params_np = np.zeros((desc.size // self.dtype.size(),), dtype=self.dtype.numpy())
        device.convert_coop_vec_matrix(
            dst=params_np, src=self._pad_rows(weights_np), dst_layout=layout
        )
        return params_np

    def set_weights(self, weights_np: np.ndarray[Any, Any]):
        self.check_initialized()
        if weights_np.shape != (self.num_outputs, self.num_inputs):
            raise ValueError(
                f"LinearLayer weights must have shape ({self.num_outputs}, {self.num_inputs}), rather than {weights_np.shape}"
            )

        if self.use_coopvec:
            self.weights.storage.copy_from_numpy(
                self._to_coopvec_layout(self.weights.device, weights_np)
            )
        else:
            self.weights.storage.copy_from_numpy(weights_np)

    def get_weights(self) -> np.ndarray[Any, Any]:
        self.check_initialized()
        weights_np = self.weights.to_numpy()

        if self.use_coopvec:
            rowmaj_weights = np.empty(
                (self.stored_outputs, self.num_inputs), dtype=self.dtype.numpy()
            )

            layout = CoopVecMatrixLayout.training_optimal
            self.weights.device.convert_coop_vec_matrix(
                dst=rowmaj_weights, src=weights_np, src_layout=layout
            )

            return rowmaj_weights[: self.num_outputs]
        else:
            return weights_np

    def set_biases(self, biases_np: np.ndarray[Any, Any]):
        self.check_initialized()
        if biases_np.shape != (self.num_outputs,):
            raise ValueError(
                f"LinearLayer biases must have shape ({self.num_outputs}), rather than {biases_np.shape}"
            )

        self.biases.storage.copy_from_numpy(self._pad_rows(biases_np))

    def get_biases(self) -> np.ndarray[Any, Any]:
        self.check_initialized()
        return self.biases.to_numpy()[: self.num_outputs]

    @property
    def type_name(self) -> str:
        base_type = "CoopVecLinearLayer" if self.use_coopvec else "LinearLayer"
        return f"{base_type}<{self.dtype}, {self.num_inputs}, {self.num_outputs}>"

    def model_init(self, module: Module, input_type: SlangType):
        input_array = RealArray.from_slangtype(input_type)
        self.num_inputs = resolve_auto(self._num_inputs, input_array.length)
        self.dtype = resolve_auto(self._dtype, input_array.dtype)
        self.use_coopvec = resolve_auto(self._use_coopvec, input_array.kind == ArrayKind.coopvec)

        if input_array.kind not in (ArrayKind.array, ArrayKind.coopvec):
            self.model_error(
                "LinearLayer only supports arrays or CoopVec as input type. "
                f"Received {input_array}"
            )

        if self.use_coopvec:
            if self.dtype != Real.half:
                self.model_error(
                    "LinearLayer currently only supports half precision as input "
                    f"when using CoopVec. Received {input_array}"
                )

            if Feature.cooperative_vector not in module.device.features:
                self.model_error(
                    "LinearLayer was requested to use the CoopVec API, "
                    "but the device does not support it."
                )
        else:
            if self.dtype not in (Real.float, Real.double):
                self.model_error(
                    "LinearLayer currently only supports float or double precision "
                    f"as input when not using CoopVec. Received {input_array}"
                )

        # Xavier uniform initialization
        fan_in = self.num_inputs
        fan_out = self.num_outputs
        std = math.sqrt(2.0 / (fan_in + fan_out))
        a = math.sqrt(3.0) * std
        weights_np = np.random.uniform(-a, a, (fan_out, fan_in)).astype(self.dtype.numpy())
        biases_np = np.zeros((self.stored_outputs,), dtype=self.dtype.numpy())

        device = module.device
        self.biases = Tensor.empty(device, biases_np.shape, str(self.dtype))
        self.biases.storage.copy_from_numpy(biases_np)

        if self.use_coopvec:
            params_np = self._to_coopvec_layout(device, weights_np)
            self.weights = Tensor.empty(device, params_np.shape, str(self.dtype))
            self.weights.storage.copy_from_numpy(params_np)
        else:
            self.weights = Tensor.empty(device, weights_np.shape, str(self.dtype))
            self.weights.storage.copy_from_numpy(weights_np)

        self.weights = self.weights.with_grads(zero=True)
        self.biases = self.biases.with_grads(zero=True)

    def model_params(self):
        return [self.weights, self.biases]

    def resolve_input_type(self, module: Module):
        if self._num_inputs is Auto:
            return None

        return RealArray(ArrayKind.array, resolve_auto(self._dtype, Real.float), self._num_inputs)

    def get_this(self):
        self.check_initialized()

        this = {
            "weights": self.weights,
            "biases": self.biases,
            "_type": self.type_name,
        }
        if self.use_coopvec:
            this["weightsData"] = self.weights.storage
            this["biasesData"] = self.biases.storage
        return this
