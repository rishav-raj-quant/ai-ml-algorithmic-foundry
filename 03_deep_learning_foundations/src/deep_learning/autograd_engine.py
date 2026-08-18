r"""
Dynamic Computational Graph & Reverse-Mode Automatic Differentiation Engine (Autograd).

Features:
- N-Dimensional Tensor operations with automatic broadcasting backprop
- Dynamic DAG construction
- Exact topological sort reverse execution
"""

from typing import Callable, List, Optional, Set, Tuple, Union
import numpy as np


class Tensor:
    """
    Multidimensional Autograd Tensor supporting dynamic reverse-mode automatic differentiation.
    """

    def __init__(
        self,
        data: Union[float, int, list, np.ndarray],
        requires_grad: bool = False,
        _children: Tuple["Tensor", ...] = (),
        _op: str = "",
    ) -> None:
        self.data = np.asarray(data, dtype=np.float64)
        self.requires_grad = requires_grad
        self.grad: Optional[np.ndarray] = np.zeros_like(self.data) if requires_grad else None
        self._backward: Callable[[], None] = lambda: None
        self._prev: Set["Tensor"] = set(_children)
        self._op = _op

    @property
    def shape(self) -> Tuple[int, ...]:
        return self.data.shape

    @property
    def ndim(self) -> int:
        return self.data.ndim

    def __repr__(self) -> str:
        return f"Tensor({self.data}, requires_grad={self.requires_grad})"

    def _unbroadcast(self, grad: np.ndarray, target_shape: Tuple[int, ...]) -> np.ndarray:
        """Sums out broadcasted dimensions to match target tensor shape during backprop."""
        grad_ndim = grad.ndim
        target_ndim = len(target_shape)
        # Sum leading broadcast dimensions
        for _ in range(grad_ndim - target_ndim):
            grad = np.sum(grad, axis=0)
        # Sum along expanded singleton dimensions
        for i, dim in enumerate(target_shape):
            if dim == 1:
                grad = np.sum(grad, axis=i, keepdims=True)
        return grad

    def backward(self, grad: Optional[np.ndarray] = None) -> None:
        """Executes full reverse-mode automatic differentiation through the dynamic computational DAG."""
        if not self.requires_grad:
            return

        if grad is None:
            if self.data.size != 1:
                raise RuntimeError("Grad can only be created implicitly for scalar outputs.")
            self.grad = np.ones_like(self.data)
        else:
            self.grad = np.asarray(grad, dtype=np.float64)

        # Build topological sort of the graph
        topo: List[Tensor] = []
        visited: Set[Tensor] = set()

        def build_topo(v: Tensor) -> None:
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)

        build_topo(self)

        # Execute backward functions in reverse topological order
        for node in reversed(topo):
            node._backward()

    def zero_grad(self) -> None:
        if self.grad is not None:
            self.grad.fill(0.0)

    # --- Operator Overloads ---

    def __add__(self, other: Union["Tensor", float, int, np.ndarray]) -> "Tensor":
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(
            self.data + other.data,
            requires_grad=self.requires_grad or other.requires_grad,
            _children=(self, other),
            _op="+",
        )

        def _backward() -> None:
            if self.requires_grad and self.grad is not None:
                self.grad += self._unbroadcast(out.grad, self.shape)
            if other.requires_grad and other.grad is not None:
                other.grad += self._unbroadcast(out.grad, other.shape)

        out._backward = _backward
        return out

    def __radd__(self, other: Union[float, int, np.ndarray]) -> "Tensor":
        return self.__add__(other)

    def __sub__(self, other: Union["Tensor", float, int, np.ndarray]) -> "Tensor":
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(
            self.data - other.data,
            requires_grad=self.requires_grad or other.requires_grad,
            _children=(self, other),
            _op="-",
        )

        def _backward() -> None:
            if self.requires_grad and self.grad is not None:
                self.grad += self._unbroadcast(out.grad, self.shape)
            if other.requires_grad and other.grad is not None:
                other.grad -= self._unbroadcast(out.grad, other.shape)

        out._backward = _backward
        return out

    def __rsub__(self, other: Union[float, int, np.ndarray]) -> "Tensor":
        return Tensor(other).__sub__(self)

    def __mul__(self, other: Union["Tensor", float, int, np.ndarray]) -> "Tensor":
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(
            self.data * other.data,
            requires_grad=self.requires_grad or other.requires_grad,
            _children=(self, other),
            _op="*",
        )

        def _backward() -> None:
            if self.requires_grad and self.grad is not None:
                self.grad += self._unbroadcast(out.grad * other.data, self.shape)
            if other.requires_grad and other.grad is not None:
                other.grad += self._unbroadcast(out.grad * self.data, other.shape)

        out._backward = _backward
        return out

    def __rmul__(self, other: Union[float, int, np.ndarray]) -> "Tensor":
        return self.__mul__(other)

    def __matmul__(self, other: "Tensor") -> "Tensor":
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(
            self.data @ other.data,
            requires_grad=self.requires_grad or other.requires_grad,
            _children=(self, other),
            _op="@",
        )

        def _backward() -> None:
            if self.requires_grad and self.grad is not None:
                self.grad += out.grad @ other.data.T
            if other.requires_grad and other.grad is not None:
                other.grad += self.data.T @ out.grad

        out._backward = _backward
        return out

    def __truediv__(self, other: Union["Tensor", float, int]) -> "Tensor":
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(
            self.data / other.data,
            requires_grad=self.requires_grad or other.requires_grad,
            _children=(self, other),
            _op="/",
        )

        def _backward() -> None:
            if self.requires_grad and self.grad is not None:
                self.grad += self._unbroadcast(out.grad / other.data, self.shape)
            if other.requires_grad and other.grad is not None:
                other.grad += self._unbroadcast(- out.grad * self.data / (other.data ** 2), other.shape)

        out._backward = _backward
        return out

    def __neg__(self) -> "Tensor":
        return self * -1.0

    def sum(self, axis: Optional[Union[int, Tuple[int, ...]]] = None, keepdims: bool = False) -> "Tensor":
        out_data = np.sum(self.data, axis=axis, keepdims=keepdims)
        out = Tensor(out_data, requires_grad=self.requires_grad, _children=(self,), _op="sum")

        def _backward() -> None:
            if self.requires_grad and self.grad is not None:
                if not keepdims and axis is not None:
                    # Expand axes for broadcast
                    expanded_grad = out.grad
                    if isinstance(axis, int):
                        expanded_grad = np.expand_dims(expanded_grad, axis=axis)
                    else:
                        for ax in sorted(axis):
                            expanded_grad = np.expand_dims(expanded_grad, axis=ax)
                    self.grad += np.broadcast_to(expanded_grad, self.shape)
                else:
                    self.grad += np.broadcast_to(out.grad, self.shape)

        out._backward = _backward
        return out

    def mean(self, axis: Optional[Union[int, Tuple[int, ...]]] = None, keepdims: bool = False) -> "Tensor":
        n_elem = self.data.size if axis is None else (self.data.size / np.sum(self.data, axis=axis, keepdims=keepdims).size)
        return self.sum(axis=axis, keepdims=keepdims) / float(n_elem)

    def relu(self) -> "Tensor":
        out_data = np.maximum(self.data, 0.0)
        out = Tensor(out_data, requires_grad=self.requires_grad, _children=(self,), _op="relu")

        def _backward() -> None:
            if self.requires_grad and self.grad is not None:
                self.grad += out.grad * (self.data > 0.0)

        out._backward = _backward
        return out

    def tanh(self) -> "Tensor":
        out_data = np.tanh(self.data)
        out = Tensor(out_data, requires_grad=self.requires_grad, _children=(self,), _op="tanh")

        def _backward() -> None:
            if self.requires_grad and self.grad is not None:
                self.grad += out.grad * (1.0 - out_data ** 2)

        out._backward = _backward
        return out
