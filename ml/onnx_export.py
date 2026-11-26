"""Keras LSTM 회귀 모델 → ONNX 변환

tf2onnx(keras `model.export(format="onnx")`의 내부 구현)는 protobuf~=3.20 에 고정되어
TensorFlow 2.20(protobuf 5.x)과 충돌한다. 대신 학습된 가중치를 읽어 ONNX 표준
LSTM/MatMul 그래프를 직접 구성한다. 필요 패키지: onnx (검증 시 onnxruntime)

지원 레이어: InputLayer, LSTM, Dropout(추론 시 no-op), Dense
"""
from typing import Optional

import numpy as np

ONNX_OPSET = 17
ONNX_IR_VERSION = 8          # opset 17 최소 IR 버전 (구버전 런타임 호환)
INPUT_NAME = "input"         # [batch, window, features] float32
OUTPUT_NAME = "output"       # [batch, 1] float32

_ACTIVATIONS = {"sigmoid": "Sigmoid", "tanh": "Tanh", "relu": "Relu"}


def _activation_name(act) -> str:
    return act if isinstance(act, str) else getattr(act, "__name__", str(act))


def _keras_gates_to_onnx(w: np.ndarray, units: int) -> np.ndarray:
    """마지막 축의 게이트 순서 변경: Keras (i, f, c, o) → ONNX (i, o, f, c)"""
    i, f, c, o = (w[..., k * units:(k + 1) * units] for k in range(4))
    return np.concatenate([i, o, f, c], axis=-1)


def keras_to_onnx_bytes(model) -> bytes:
    """Keras Sequential LSTM 모델을 직렬화된 ONNX 모델(bytes)로 변환"""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    _, window, n_features = model.input_shape

    nodes, initializers = [], []

    def const(name: str, arr) -> str:
        initializers.append(numpy_helper.from_array(np.asarray(arr), name))
        return name

    # LSTM 입력은 [seq, batch, feat] (layout=0) → 배치 우선 입력을 전치
    nodes.append(helper.make_node("Transpose", [INPUT_NAME], ["x_seq"], perm=[1, 0, 2]))
    cur, is_sequence = "x_seq", True

    for idx, layer in enumerate(model.layers):
        kind = layer.__class__.__name__
        p = f"l{idx}"

        if kind in ("InputLayer", "Dropout"):
            continue

        if kind == "LSTM":
            if not is_sequence:
                raise ValueError(f"[{layer.name}] 시퀀스가 아닌 입력에 LSTM 적용 불가")
            cfg = layer.get_config()
            if cfg.get("go_backwards") or cfg.get("stateful") or cfg.get("return_state"):
                raise ValueError(f"[{layer.name}] go_backwards/stateful/return_state 미지원")
            act = _activation_name(layer.activation)
            rec_act = _activation_name(layer.recurrent_activation)
            if act not in _ACTIVATIONS or rec_act not in _ACTIVATIONS:
                raise ValueError(f"[{layer.name}] 미지원 활성화 함수: {act}/{rec_act}")

            units = layer.units
            weights = layer.get_weights()
            kernel, recurrent = weights[0], weights[1]
            bias = weights[2] if layer.use_bias else np.zeros(4 * units, np.float32)

            W = _keras_gates_to_onnx(kernel, units).T[None].astype(np.float32)      # [1, 4u, in]
            R = _keras_gates_to_onnx(recurrent, units).T[None].astype(np.float32)   # [1, 4u, u]
            B = np.concatenate([_keras_gates_to_onnx(bias, units),
                                np.zeros(4 * units)])[None].astype(np.float32)      # [1, 8u] (Wb, Rb)

            nodes.append(helper.make_node(
                "LSTM",
                [cur, const(f"{p}_W", W), const(f"{p}_R", R), const(f"{p}_B", B)],
                [f"{p}_Y", f"{p}_Yh"],
                hidden_size=units,
                # (게이트 f, 후보 g, 출력 h) = (recurrent_activation, activation, activation)
                activations=[_ACTIVATIONS[rec_act], _ACTIVATIONS[act], _ACTIVATIONS[act]],
            ))
            if layer.return_sequences:
                # Y: [seq, 1, batch, u] → [seq, batch, u]
                nodes.append(helper.make_node(
                    "Squeeze", [f"{p}_Y", const(f"{p}_ax", np.array([1], np.int64))], [f"{p}_out"]))
            else:
                # Y_h: [1, batch, u] → [batch, u]
                nodes.append(helper.make_node(
                    "Squeeze", [f"{p}_Yh", const(f"{p}_ax", np.array([0], np.int64))], [f"{p}_out"]))
                is_sequence = False
            cur = f"{p}_out"
            continue

        if kind == "Dense":
            if is_sequence:
                raise ValueError(f"[{layer.name}] 시퀀스 출력에 대한 Dense 미지원")
            weights = layer.get_weights()
            kernel = weights[0].astype(np.float32)
            nodes.append(helper.make_node("MatMul", [cur, const(f"{p}_K", kernel)], [f"{p}_mm"]))
            out = f"{p}_mm"
            if layer.use_bias:
                nodes.append(helper.make_node(
                    "Add", [out, const(f"{p}_b", weights[1].astype(np.float32))], [f"{p}_add"]))
                out = f"{p}_add"
            act = _activation_name(layer.activation)
            if act != "linear":
                if act not in _ACTIVATIONS:
                    raise ValueError(f"[{layer.name}] 미지원 활성화 함수: {act}")
                nodes.append(helper.make_node(_ACTIVATIONS[act], [out], [f"{p}_act"]))
                out = f"{p}_act"
            cur = out
            continue

        raise ValueError(f"미지원 레이어: {kind} ({layer.name})")

    if is_sequence:
        raise ValueError("마지막 출력이 시퀀스입니다 (마지막 LSTM은 return_sequences=False 여야 함)")

    nodes.append(helper.make_node("Identity", [cur], [OUTPUT_NAME]))
    graph = helper.make_graph(
        nodes, "stocksense_lstm",
        [helper.make_tensor_value_info(INPUT_NAME, TensorProto.FLOAT, ["batch", window, n_features])],
        [helper.make_tensor_value_info(OUTPUT_NAME, TensorProto.FLOAT, ["batch", 1])],
        initializer=initializers,
    )
    onnx_model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", ONNX_OPSET)], producer_name="stocksense")
    onnx_model.ir_version = ONNX_IR_VERSION
    onnx.checker.check_model(onnx_model)
    return onnx_model.SerializeToString()


def verify_onnx(model, onnx_bytes: bytes, sample: np.ndarray,
                keras_pred: Optional[np.ndarray] = None, atol: float = 1e-4) -> float:
    """같은 입력에 대해 Keras와 ONNX 출력을 비교. 허용 오차 초과 시 ValueError

    Returns: 최대 절대 오차
    """
    import onnxruntime as ort

    sample = np.asarray(sample, dtype=np.float32)
    if keras_pred is None:
        keras_pred = model.predict(sample, verbose=0)
    keras_pred = np.asarray(keras_pred, dtype=np.float32).reshape(-1)

    sess = ort.InferenceSession(onnx_bytes, providers=["CPUExecutionProvider"])
    onnx_pred = sess.run([OUTPUT_NAME], {INPUT_NAME: sample})[0].reshape(-1)

    max_diff = float(np.max(np.abs(keras_pred - onnx_pred)))
    if not np.isfinite(max_diff) or max_diff > atol:
        raise ValueError(f"ONNX 변환 결과 불일치: max_abs_diff={max_diff:.3e} (허용 {atol:.0e})")
    return max_diff
