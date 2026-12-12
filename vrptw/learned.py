"""RouteFinder RF-TE 预训练模型推理封装。

模型加载在求解计时之外；runtime 包含单实例张量转换、推理、增强解选择和路线还原。
模型自报的归一化 reward 只用于选择增强候选，绝不作为 Solomon 目标值。
"""

from __future__ import annotations

import hashlib
import time
import warnings
from functools import lru_cache
from pathlib import Path

from .checker import check
from .instance import Instance
from .routefinder_adapter import (
    DEFAULT_COORDINATE_SCALE,
    ROUTEFINDER_COMMIT,
    ROUTEFINDER_VERSION,
    actions_to_routes,
    instance_to_arrays,
    normalization_metadata,
)
from .solution import Solution

DECODE_AUGMENT = {"greedy": 1, "dihedral8": 8}


class RouteFinderRunner:
    """可复用的 RF-TE 模型；加载一次后可求解多个同规模算例。"""

    def __init__(self, checkpoint: str | Path, device: str = "auto"):
        try:
            import torch
            from rl4co.data.transforms import StateAugmentation
            from rl4co.utils.ops import gather_by_index, unbatchify
            from routefinder.envs import MTVRPEnv
            from routefinder.models import RouteFinderBase
            from tensordict import TensorDict
        except ImportError as exc:
            raise ImportError(
                "RouteFinder 推理需要可选依赖；请在 WSL 项目根目录运行 "
                "`uv sync --group dev --extra routefinder`，并准备官方 RF-TE checkpoint。"
            ) from exc

        self._torch = torch
        self._TensorDict = TensorDict
        self._StateAugmentation = StateAugmentation
        self._gather_by_index = gather_by_index
        self._unbatchify = unbatchify
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise ValueError("请求了 CUDA，但当前 PyTorch 检测不到可用 GPU")
        self.device = torch.device(device)
        self.checkpoint = str(Path(checkpoint).expanduser().resolve())
        if not Path(self.checkpoint).is_file():
            raise FileNotFoundError(f"找不到 RouteFinder checkpoint：{self.checkpoint}")

        torch.set_float32_matmul_precision("medium")
        self._synchronize()
        load_start = time.perf_counter()
        model = _load_official_checkpoint(RouteFinderBase, self.checkpoint)
        self.policy = model.policy.to(self.device).eval()
        self.env = MTVRPEnv()
        self._synchronize()
        self.load_time_s = time.perf_counter() - load_start
        self.checkpoint_sha256 = _sha256(self.checkpoint)
        gpu_name = (torch.cuda.get_device_name(self.device)
                    if self.device.type == "cuda" else None)
        self.metadata = {
            "checkpoint": self.checkpoint,
            "checkpoint_sha256": self.checkpoint_sha256,
            "model_load_time_s": self.load_time_s,
            "device": str(self.device),
            "gpu_name": gpu_name,
            "torch_version": torch.__version__,
            "routefinder_version": ROUTEFINDER_VERSION,
            "routefinder_commit": ROUTEFINDER_COMMIT,
            "model": "RF-TE",
        }

    def _synchronize(self) -> None:
        if self.device.type == "cuda":
            self._torch.cuda.synchronize(self.device)

    def infer(self, arrays: dict, decode: str, seed: int):
        """返回动作序列和推理诊断；dihedral8 按模型 reward 选最佳增强。"""
        torch = self._torch
        num_augment = DECODE_AUGMENT[decode]
        td = self._TensorDict(
            {key: torch.as_tensor(value) for key, value in arrays.items()},
            batch_size=[1],
        )
        td = self.env.reset(td).to(self.device)
        if num_augment > 1:
            td = self._StateAugmentation(
                num_augment=num_augment, augment_fn="dihedral8"
            )(td)

        torch.manual_seed(seed)
        self._synchronize()
        inference_start = time.perf_counter()
        with torch.inference_mode():
            if self.device.type == "cuda":
                with torch.amp.autocast("cuda"):
                    out = self.policy(
                        td, self.env, phase="test", num_starts=1, return_actions=True
                    )
            else:
                out = self.policy(
                    td, self.env, phase="test", num_starts=1, return_actions=True
                )
        self._synchronize()
        inference_time = time.perf_counter() - inference_start

        selected_augmentation = 0
        if num_augment > 1:
            # 与官方 test.py 相同：先还原 [batch, augment]，再取 reward 最大的动作。
            rewards = self._unbatchify(out["reward"], (num_augment, 1))
            best = rewards.argmax(dim=1)
            actions_by_augment = self._unbatchify(out["actions"], (num_augment, 1))
            actions = self._gather_by_index(actions_by_augment, best)
            selected_augmentation = int(best[0].item())
            selected_reward = float(rewards[0, best[0]].item())
        else:
            actions = out["actions"]
            selected_reward = float(out["reward"][0].item())
        info = {
            "decode": decode,
            "num_augment": num_augment,
            "num_starts": 1,
            "batch_size": 1,
            "inference_time_s": inference_time,
            "selected_augmentation": selected_augmentation,
            "selected_model_reward": selected_reward,
        }
        return actions[0], info


def _load_official_checkpoint(model_cls, checkpoint: str):
    """加载受信任的官方 checkpoint，并避免 RL4CO 转发加载专用参数。"""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*weights_only.*", category=FutureWarning)
        warnings.filterwarnings(
            "ignore", message=r"Attribute '(env|policy)' is an instance of `nn.Module`.*"
        )
        # Lightning 2.5.2 的 pl_load 默认 weights_only=False，可读取含 MTVRPEnv
        # 等 Python 对象的官方 checkpoint。RL4CO v0.6.0 会把额外 kwargs 当作模型
        # 超参数继续转发，因此这里不能传 weights_only；也不要加载来源不明的权重。
        # 独立推理不使用训练 baseline，跳过其 setup，避免初始化无关的验证/测试数据。
        return model_cls.load_from_checkpoint(
            checkpoint, map_location="cpu", strict=False, load_baseline=False
        )


@lru_cache(maxsize=4)
def _cached_runner(checkpoint: str, device: str) -> RouteFinderRunner:
    return RouteFinderRunner(checkpoint, device=device)


def solve(inst: Instance, checkpoint: str | Path | None = None, *,
          decode: str = "greedy", device: str = "auto", seed: int = 42,
          coordinate_scale: float = DEFAULT_COORDINATE_SCALE,
          runner=None) -> Solution:
    """求解单个实例；runner 参数用于复用模型，也便于无 torch 的适配层测试。"""
    if decode not in DECODE_AUGMENT:
        raise ValueError(f"未知 RouteFinder 解码方式 {decode!r}；可选 {list(DECODE_AUGMENT)}")
    if runner is None:
        if checkpoint is None:
            raise ValueError("RouteFinder 推理必须显式提供 checkpoint")
        runner = _cached_runner(str(Path(checkpoint).expanduser().resolve()), device)

    synchronize = getattr(runner, "_synchronize", None)
    if synchronize is not None:
        synchronize()
    start = time.perf_counter()
    arrays = instance_to_arrays(inst, coordinate_scale=coordinate_scale)
    actions, inference_meta = runner.infer(arrays, decode=decode, seed=seed)
    routes = actions_to_routes(actions, inst.n)
    runtime = time.perf_counter() - start

    result = check(inst, routes)
    meta = {
        **runner.metadata,
        **inference_meta,
        "runtime": runtime,
        "time_limit": None,
        "seed": seed,
        "status": "feasible" if result.feasible else "infeasible",
        "objective": result.distance if result.feasible else None,
        "errors": result.errors,
        "trace": [(runtime, result.distance)] if result.feasible else [],
        "normalization": normalization_metadata(inst, coordinate_scale),
    }
    return Solution(routes, method="routefinder", meta=meta)


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
